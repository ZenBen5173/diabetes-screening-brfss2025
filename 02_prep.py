"""Phase 2-3: data understanding statistics, cleaning and the stratified 80/20 split."""
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.model_selection import train_test_split
from common import clean, PREDICTORS, NUMERIC, TARGET, SEED

raw = pd.read_parquet("brfss2025_subset.parquet")
out = {"raw_rows": len(raw)}
out["target_raw_counts"] = {str(int(k)) if k == k else "NaN": int(v)
                            for k, v in raw["DIABETE4"].value_counts(dropna=False).items()}

df = clean(raw)
out["rows_after_target_filter"] = len(df)
out["prevalence_unweighted"] = df[TARGET].mean()
out["prevalence_weighted"] = np.average(df[TARGET], weights=df["_LLCPWT"])

# Missing values after recoding
miss = (df[PREDICTORS].isna().mean() * 100).round(2).sort_values(ascending=False)
out["missing_pct"] = miss.to_dict()
dropped = miss[miss > 30].index.tolist()
out["dropped_over_30pct_missing"] = dropped
keep = [c for c in PREDICTORS if c not in dropped]

# Association with the target: chi-square + Cramer's V (categorical), Mann-Whitney (numeric)
assoc = []
for c in keep:
    s = df[[c, TARGET]].dropna()
    if c in NUMERIC:
        u, p = mannwhitneyu(s.loc[s[TARGET] == 1, c], s.loc[s[TARGET] == 0, c])
        r = 1 - 2 * u / (s[TARGET].sum() * (len(s) - s[TARGET].sum()))  # rank-biserial
        assoc.append({"variable": c, "test": "Mann-Whitney", "p": p, "effect": abs(r)})
    else:
        tab = pd.crosstab(s[c], s[TARGET])
        chi2, p, dof, _ = chi2_contingency(tab)
        v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        assoc.append({"variable": c, "test": "Chi-square", "p": p, "effect": v})
assoc = pd.DataFrame(assoc).sort_values("effect", ascending=False)
assoc.to_csv("results/assoc.csv", index=False)
out["association"] = assoc.round(4).to_dict("records")

# Stratified 80/20 split BEFORE any fitting
train, test = train_test_split(df[keep + [TARGET, "_LLCPWT"]], test_size=0.2,
                               stratify=df[TARGET], random_state=SEED)
train.to_parquet("train.parquet"); test.to_parquet("test.parquet")
out["train_rows"], out["test_rows"] = len(train), len(test)
out["train_prev"], out["test_prev"] = train[TARGET].mean(), test[TARGET].mean()
out["predictors_used"] = keep
json.dump(out, open("results/01_data_understanding.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("association", "missing_pct")}, indent=1, default=float))
print(miss.head(6).to_string()); print(assoc.round(3).to_string(index=False))
