# Diabetes screening on BRFSS 2025

Code and results for the group report "Who Should Be Screened First? Interpretable and Fair Diabetes Risk Prediction on BRFSS 2025". Three models (MLP, Random Forest and XGBoost) use 25 survey questions to find U.S. adults who are likely to have diabetes. Everything is written in Python.

## Get the data

The survey file is not stored here because of its size. Download the 2025 data in SAS Transport format from the CDC page https://www.cdc.gov/brfss/annual_data/annual_2025.html, unzip it and save it as `raw/LLCP2025.XPT`.

## Run the code

| Order | File | What it does |
|---|---|---|
| 1 | `01_extract.py` | Reads the CDC file with pandas and keeps the 28 columns we need |
| 2 | `01_preprocessing.ipynb` | Explores and cleans the data, with a chart for each decision |
| 3 | `02_prep.py` | Tests the link of each question with diabetes and makes the 80/20 split |
| 4 | `02b_prep_checks.py` | Checks for missing answers, repeated rows and overlap |
| 5 | `02_mlp.ipynb` | Trains, tunes and tests the MLP |
| 6 | `RandomForest.ipynb` | Trains, tunes and tests the Random Forest (run on Google Colab) |
| 7 | `04_xgboost.ipynb` | Trains, tunes and tests XGBoost |
| 8 | `05_error_analysis.py` | Shows who the models find, miss and wrongly flag |

`common.py` holds the settings that every file shares, such as the cleaning rules, the folds and the random seed of 42. Create the folder `results` before the first run if it does not exist.

## Packages

    pip install pandas pyarrow numpy scipy scikit-learn imbalanced-learn xgboost shap matplotlib

The exact versions used are in Table A1 of the report.

## Results

`results/` has the numbers behind the tables, and `figures/` has the figures of the report.
