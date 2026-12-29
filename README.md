# Who should be screened for diabetes first?

This project uses the 2025 BRFSS, a yearly telephone survey of U.S. adults run by CDC, to find people who are likely to have diabetes from their answers to 25 questions. We trained a neural network (MLP), a Random Forest and XGBoost, and each one finds at least 80 of every 100 people with diabetes.

<p align="center"><img src="figures/fig12_per_1000.png" width="620" alt="Result of the MLP for 1,000 adults: 118 found, 28 missed, 271 false alarms and 583 correctly left alone"></p>

In a group of 1,000 adults, about 146 have diabetes, and the MLP finds 118 of them. A health department would test 389 people to find these 118, while testing 389 people at random would find only about 57.

This is the code for the group report "Who Should Be Screened First? Interpretable and Fair Diabetes Risk Prediction on BRFSS 2025".

**Jump to:** [Method](#method) · [Data](#data) · [Results](#results) · [Risk factors](#risk-factors) · [Fairness](#fairness) · [Run it yourself](#run-it-yourself)

## Method

<p align="center"><img src="figures/fig01_method.png" width="900" alt="Steps of the study, from the CDC survey file to the final test"></p>

The 71,076 people in the orange block are locked away before any model is trained, so the final test uses only people the models have never seen. Every model goes through the same four runs, which are the default settings, three ways to handle class imbalance, a search for better settings and a check on more data with 5-fold cross-validation.

## Data

<p align="center"><img src="figures/fig04_strength.png" width="640" alt="Strength of the link between each question and diabetes"></p>

High blood pressure has the strongest link with diabetes, because about 26 of every 100 people who have it also have diabetes, compared with about 7 of every 100 people without it. No single answer can identify diabetes alone, so the models have to use the answers together.

<p align="center"><img src="figures/fig06_class_balance.png" width="560" alt="Effect of three ways to handle class imbalance on the tuning data"></p>

Only about 15 of every 100 people have diabetes, so a model that gets no help misses most of them. Class weights make a mistake on a person with diabetes count more, and at a threshold of 0.5 this raises the number found from between 6 and 15 to between 73 and 82 of every 100.

## Results

<p align="center"><img src="figures/fig07_default_to_final.png" width="680" alt="Change from the default model to the final model on the test set"></p>

All three models improved from finding about one in six people with diabetes to finding four in five. The price is more false alarms, because only about 30 of every 100 people they flag really have diabetes.

| Test set of 71,076 people | MLP | Random Forest | XGBoost |
|---|---:|---:|---:|
| Recall, the share of people with diabetes who are found | **0.810** | 0.803 | 0.801 |
| Precision, the share of flagged people who have diabetes | 0.303 | 0.302 | **0.306** |
| F1-score, the balance of recall and precision | 0.441 | 0.439 | **0.442** |
| ROC-AUC, the ranking quality, where 0.5 is guessing | **0.822** | 0.818 | **0.822** |
| Recall with survey weights, for all U.S. adults | **0.806** | 0.798 | 0.794 |
| Time to score 1,000 people | **2.0 ms** | 42.3 ms | 4.1 ms |
| Space on disk | 0.16 MB | 79.4 MB | **0.10 MB** |

The scores are very close, so we chose the MLP because it is the only model that keeps recall above 0.80 when the results are weighted to stand for all U.S. adults. The Random Forest ran on a different computer from the other two models, so its time should be compared with care.

<p align="center"><img src="figures/figA1_confusion.png" width="900" alt="Number of people found, missed, wrongly flagged and correctly left alone by each model"></p>

## Risk factors

<p align="center"><img src="figures/fig09_importance.png" width="900" alt="Most important questions for each model"></p>

General health, high blood pressure and BMI group are in the top five of all three models, which the darker bars show. Age leads in the MLP and XGBoost, while the Random Forest puts high blood pressure first.

<p align="center"><img src="figures/fig13_profiles.png" width="680" alt="Health of people who were found, missed, wrongly flagged or correctly left alone by the MLP"></p>

The people the MLP misses look healthy on paper, because only 36% of them have high blood pressure, compared with 83% of the people it finds. Most of them are missed by XGBoost as well, so better questions or a simple blood test would probably help more than a more complex model.

## Fairness

<p align="center"><img src="figures/fig11_fairness.png" width="600" alt="Recall of the MLP in each group before and after separate thresholds"></p>

With one threshold for everyone, the MLP finds 87 of every 100 people with diabetes aged 65 and over, but only 40 of every 100 aged 18 to 44. When each age group gets its own threshold, the gap falls from 46.9 to 3.5 points, although this means about 14 extra tests for each extra young person found.

<p align="center"><img src="figures/fig14_scores_by_age.png" width="640" alt="Risk scores of people with diabetes in three age groups"></p>

The MLP can tell which young people have diabetes, but it gives young people lower scores in general, so the shared line at 0.504 cuts their group in the wrong place.

## Limits

About 27.6% of U.S. adults with diabetes do not know that they have it, and the survey counts them as people without diabetes. The models therefore learn who has been diagnosed, and they should only be used to decide who gets a proper medical test first.

## Run it yourself

### Get the data

The survey file is not stored here because of its size. Download the 2025 data in SAS Transport format from the CDC page https://www.cdc.gov/brfss/annual_data/annual_2025.html, unzip it and save it as `raw/LLCP2025.XPT`.

### Run the code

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

### Packages

    pip install pandas pyarrow numpy scipy scikit-learn imbalanced-learn xgboost shap matplotlib

The exact versions used are in Table A1 of the report.

### Folders

`results/` has the numbers behind the tables, and `figures/` has all 15 figures of the report.
