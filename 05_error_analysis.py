"""Who the final models find, miss and wrongly flag on the test set (report, Section V).

Needs brfss2025_subset.parquet (made by 01_extract.py) and the saved test predictions
in results/. The row index of the predictions matches the cleaned data."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from common import AGE_GROUP, INCOME, TARGET, clean

df = clean(pd.read_parquet("brfss2025_subset.parquet"))
mlp = pd.read_parquet("results/mlp_pred.parquet")
xgb = pd.read_parquet("results/xgb_pred.parquet")
test = df.loc[mlp.index].copy()
assert (test[TARGET].values == mlp.y.values).all(), "rows do not match"
test["p"], test["p_xgb"] = mlp.p_mlp.values, xgb.p_xgb.values
test["age"], test["income"] = test._AGEG5YR.map(AGE_GROUP), test._INCOMG1.map(INCOME)


def flag_top(p, n):
    """Flag the n people with the highest risk score."""
    return p >= np.sort(p.values)[::-1][n - 1]


# Number of people flagged by each final model at its own threshold
test["flag"] = flag_top(test.p, 8398 + 19284)
test["flag_xgb"] = flag_top(test.p_xgb, 8300 + 18855)
sick = test[TARGET] == 1

print("MLP and XGBoost agree on", round((test.flag == test.flag_xgb).mean() * 100, 1), "% of people")
print("Missed by both models:", (sick & ~test.flag & ~test.flag_xgb).sum(), "of", (sick & ~test.flag).sum())

for col in ("age", "income"):
    print("\nResults by", col)
    print(pd.DataFrame([{
        "group": g, "diabetes %": round(s[TARGET].mean() * 100, 1),
        "ROC-AUC": round(roc_auc_score(s[TARGET], s.p), 3),
        "median score of cases": round(s.loc[s[TARGET] == 1, "p"].median(), 2),
        "found": ((s[TARGET] == 1) & s.flag).sum(), "missed": ((s[TARGET] == 1) & ~s.flag).sum(),
        "false alarms": ((s[TARGET] == 0) & s.flag).sum()} for g, s in test.groupby(col)]).to_string(index=False))

signs = {"High blood pressure": ("BPHIGH6", [1]), "High cholesterol": ("TOLDHI3", [1]), "Obese": ("_BMI5CAT", [4]),
         "Fair or poor health": ("GENHLTH", [4, 5]), "Difficulty walking": ("DIFFWALK", [1]), "Prediabetes": ("DIABETE4", [4])}
groups = {"found": sick & test.flag, "missed": sick & ~test.flag,
          "false alarm": ~sick & test.flag, "correctly left alone": ~sick & ~test.flag}
print("\n% of people in each group with each sign")
print(pd.DataFrame({g: {n: round(test.loc[m, c].dropna().isin(v).mean() * 100, 1) for n, (c, v) in signs.items()}
                    for g, m in groups.items()}).to_string())

y = test.sort_values("p", ascending=False)[TARGET].values
print("\nCases found when the highest scores are tested first")
for share in (.05, .1, .2, .3, .4, .5):
    print(f"{share:.0%} tested: {y[:int(len(y) * share)].sum() / y.sum():.1%} of cases")
