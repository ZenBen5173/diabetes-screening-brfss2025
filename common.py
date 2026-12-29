"""Shared settings and cleaning for the BRFSS 2025 diabetes pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "DIABETES"

NUMERIC = ["PHYSHLTH", "MENTHLTH"]
CATEGORICAL = ["_BMI5CAT", "BPHIGH6", "TOLDHI3", "_MICHD", "CVDSTRK3", "CHCKDNY2",
               "_TOTINDA", "_FRTLT1A", "_VEGLT1A", "_SMOKER3", "_RFDRHV9",
               "GENHLTH", "DIFFWALK",
               "_AGEG5YR", "_SEX", "_RACEGR3", "_INCOMG1", "_EDUCAG", "_URBSTAT",
               "_HLTHPL2", "PERSDOC3", "MEDCOST1", "CHECKUP1"]
PREDICTORS = CATEGORICAL[:12] + NUMERIC + CATEGORICAL[12:]

# Codes that mean "don't know", "refused" or "not asked", per the 2025 codebook
MISSING_CODES = {
    "BPHIGH6": [7, 9], "TOLDHI3": [7, 9], "CVDSTRK3": [7, 9], "CHCKDNY2": [7, 9],
    "_TOTINDA": [9], "_FRTLT1A": [9], "_VEGLT1A": [9], "_SMOKER3": [9], "_RFDRHV9": [9],
    "GENHLTH": [7, 9], "DIFFWALK": [7, 9], "_AGEG5YR": [14], "_RACEGR3": [9],
    "_INCOMG1": [9], "_EDUCAG": [9], "_HLTHPL2": [9], "PERSDOC3": [7, 9],
    "MEDCOST1": [7, 9], "CHECKUP1": [7, 9], "PHYSHLTH": [77, 99], "MENTHLTH": [77, 99],
}

# Group labels for fairness reporting
AGE_GROUP = {**{k: "18-44" for k in range(1, 6)}, **{k: "45-64" for k in range(6, 10)},
             **{k: "65+" for k in range(10, 14)}}
SEX = {1: "Male", 2: "Female"}
RACE = {1: "White", 2: "Black", 3: "Other", 4: "Multiracial", 5: "Hispanic"}
INCOME = {1: "<15k", 2: "15-25k", 3: "25-35k", 4: "35-50k", 5: "50-100k", 6: "100-200k", 7: "200k+"}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Recode target and special codes. Returns rows with a valid target only."""
    df = raw.copy()
    # Target: 1 = told has diabetes; 2 pregnancy-only, 3 no, 4 prediabetes -> 0; 7/9/NaN dropped
    df = df[df["DIABETE4"].isin([1, 2, 3, 4])]
    df[TARGET] = (df["DIABETE4"] == 1).astype(int)
    for col, codes in MISSING_CODES.items():
        df.loc[df[col].isin(codes), col] = np.nan
    for col in ["PHYSHLTH", "MENTHLTH"]:
        df.loc[df[col] == 88, col] = 0  # 88 = none
    return df.reset_index(drop=True)


# Categorical predictors with >= 2% missing keep "missing" as its own level (-1), because
# missingness is informative (e.g. TOLDHI3 is blank when cholesterol was never checked).
# The rest (< 2% missing) use mode imputation. Decided in 02b_prep_checks.py.
MISSING_LEVEL = ["_INCOMG1", "_VEGLT1A", "_FRTLT1A", "TOLDHI3", "_BMI5CAT", "_RFDRHV9",
                 "_SMOKER3", "DIFFWALK", "_HLTHPL2", "_RACEGR3"]
MODE_IMPUTE = [c for c in CATEGORICAL if c not in MISSING_LEVEL]


def preprocessor(missing_level=True, drop=()) -> ColumnTransformer:
    """Imputation, one-hot encoding and scaling, fitted inside each training fold only.
    missing_level=False reproduces v1 (mode imputation for every categorical)."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    mode = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    keep = lambda cols: [c for c in cols if c not in drop]
    if not missing_level:
        return ColumnTransformer([("num", num, keep(NUMERIC)), ("cat", mode, keep(CATEGORICAL))])
    miss = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1)),
                     ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, keep(NUMERIC)), ("cat", mode, keep(MODE_IMPUTE)), ("catm", miss, keep(MISSING_LEVEL))])


def lift_at(y, p, frac=0.10):
    """Lift in the top `frac` of predicted risk versus the base rate."""
    n = max(1, int(len(p) * frac))
    idx = np.argsort(-p)[:n]
    return y[idx].mean() / y.mean()


def tune_cv_split(train):
    """50k stratified tuning rows; the remaining training rows are used for 5-fold CV,
    so hyperparameter selection never sees the CV validation folds."""
    from sklearn.model_selection import train_test_split
    return train_test_split(train, train_size=50000, stratify=train[TARGET], random_state=SEED)
