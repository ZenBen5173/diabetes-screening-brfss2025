"""Phase 3 checks that justify pre-processing decisions (run on the TRAINING set only):
duplicates, informative missingness, distributions, multicollinearity, and an A/B test of
mode imputation vs a separate "missing" level."""
import json
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from common import PREDICTORS, CATEGORICAL, NUMERIC, TARGET, SEED, preprocessor

tr = pd.read_parquet("train.parquet")
out = {}

# 1. Duplicates: identical answer patterns are expected with coarse categorical survey answers
dup = tr[PREDICTORS + [TARGET]].duplicated().sum()
n_patterns = tr[PREDICTORS].drop_duplicates().shape[0]
out["duplicates"] = {"exact_duplicate_rows": int(dup), "pct": dup / len(tr) * 100, "distinct_patterns": int(n_patterns)}

# 2. Informative missingness: prevalence when missing vs present, chi-square on a missing flag
rows = []
for c in PREDICTORS:
    m = tr[c].isna()
    if m.sum() == 0: continue
    chi2, p, _, _ = chi2_contingency(pd.crosstab(m, tr[TARGET]))
    rows.append({"variable": c, "missing_pct": m.mean() * 100, "prev_missing": tr.loc[m, TARGET].mean(),
                 "prev_present": tr.loc[~m, TARGET].mean(), "chi2_p": p})
miss = pd.DataFrame(rows).sort_values("missing_pct", ascending=False)
miss.to_csv("results/02b_missingness.csv", index=False)

# 3. Distributions of numeric predictors (skew, pile-ups at 0 and 30)
dist = {c: {"mean": tr[c].mean(), "median": tr[c].median(), "skew": tr[c].skew(),
            "pct_zero": (tr[c] == 0).mean() * 100, "pct_30": (tr[c] == 30).mean() * 100} for c in NUMERIC}
out["numeric_distribution"] = dist

# 4. Multicollinearity: Cramer's V between every pair of predictors (numerics binned)
d = tr[PREDICTORS].copy()
for c in NUMERIC:
    d[c] = pd.cut(d[c], [-1, 0, 13, 30], labels=["0", "1-13", "14-30"])
pairs = []
cols = PREDICTORS
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        t = pd.crosstab(d[cols[i]], d[cols[j]])
        chi2 = chi2_contingency(t)[0]
        pairs.append({"a": cols[i], "b": cols[j], "cramers_v": np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))})
pairs = pd.DataFrame(pairs).sort_values("cramers_v", ascending=False)
pairs.to_csv("results/02b_cramers_v_pairs.csv", index=False)

# 5. A/B test: mode imputation vs "missing" level (XGBoost, 50k sample, same 5 folds)
s, _ = train_test_split(tr, train_size=50000, stratify=tr[TARGET], random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
ab = {}
for label, ml in [("mode_impute", False), ("missing_level", True)]:
    pipe = Pipeline([("prep", preprocessor(ml)), ("clf", XGBClassifier(n_estimators=300, learning_rate=0.05,
                     max_depth=6, tree_method="hist", n_jobs=-1, random_state=SEED))])
    sc = cross_val_score(pipe, s[PREDICTORS], s[TARGET], cv=cv, scoring="roc_auc")
    ab[label] = {"auc_mean": sc.mean(), "auc_sd": sc.std(ddof=1), "folds": sc.tolist()}
out["imputation_ab_test"] = ab

json.dump(out, open("results/02b_prep_checks.json", "w"), indent=2, default=float)
pd.set_option("display.width", 200)
print(json.dumps(out["duplicates"], default=float)); print(json.dumps(dist, indent=1, default=float))
print(miss.round(4).to_string(index=False)); print(pairs.head(8).round(3).to_string(index=False))
print({k: round(v["auc_mean"], 4) for k, v in ab.items()})
