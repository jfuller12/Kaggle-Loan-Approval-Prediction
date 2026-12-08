![](https://raw.githubusercontent.com/UTA-DataScience/ProjectTempate/main/UTA-DataScience-Logo.png)

# Kaggle Loan Approval Prediction

This repository holds an attempt to predict loan approval probabilities using gradient-boosted trees (CatBoost) and other classifiers on tabular applicant data from the [Kaggle Playground Series S4E10: Loan Approval Prediction](https://www.kaggle.com/competitions/playground-series-s4e10) challenge.

## Overview

* **Definition of the task / challenge:** Given information about an applicant and the requested loan (age, income, employment length, home ownership, loan intent, loan grade, amount, interest rate, and credit history), predict the probability that the applicant is approved for the loan (`loan_status`). Submissions are evaluated with the area under the ROC curve (ROC-AUC).
* **Approach:** I framed the problem as binary classification on tabular data. I compared a Logistic Regression baseline, Extra Trees, Random Forest, and CatBoost on a stratified 80/20 validation split. I also tested equal-weight probability blends of the top models, then refit the best approach on all labeled data to predict the test set.
* **Summary of the performance achieved:** The best model, CatBoost, reached a validation ROC-AUC of **0.9559**, compared with 0.9046 for the Logistic Regression baseline. Blending did not beat CatBoost alone, so the final submission uses CatBoost. Public leaderboard ROC-AUC: **[ADD SCORE]**.

## Summary of Work Done

### Data

* **Type:** Tabular data (CSV).
  * Input: 11 applicant and loan features (7 numerical, 4 categorical).
  * Output: `loan_status`, a binary target (1 = approved). The submission is a probability for each test `id`.
* **Size:**
  * `train.csv`: 58,645 rows × 13 columns (including `id` and `loan_status`)
  * `test.csv`: 39,098 rows × 12 columns
* **Instances (train, test, validation split):**
  * Training split: 46,916 rows (80%)
  * Validation split: 11,729 rows (20%), stratified so both splits keep a 14.24% positive rate
  * Test: 39,098 rows (Kaggle's hidden labels)

#### Preprocessing / Clean up

* Confirmed there are no missing values and no duplicate rows in train or test.
* Dropped `id` from the features (kept only to build the submission).
* **Scikit-learn models:** numerical features were median-imputed and standardized; categorical features were one-hot encoded (with `handle_unknown="ignore"`). All preprocessing sits inside a `Pipeline`, so it is fitted on the training split only, which prevents leakage.
* **CatBoost:** categorical features were converted to strings and passed in natively with `cat_features`. No one-hot encoding was needed.
* Noted some unrealistic values (for example, `person_age` and `person_emp_length` up to 123). They were left as is because tree models are robust to them.

#### Data Visualization

**Target distribution.** The classes are imbalanced: 50,295 applications are 0 and 8,350 are 1 (85.76% vs. 14.24%). A model that always predicted 0 would be about 86% accurate, so accuracy is misleading here. This is why ROC-AUC is the metric.

![Target distribution](figures/target_distribution.png)

**Numerical feature distributions.** `person_income`, `person_age`, and `person_emp_length` are strongly right-skewed, with a few unrealistic values (age and employment length up to 123). `loan_amnt` clusters at round numbers like 5,000, 10,000, and 15,000. `loan_int_rate` has several peaks, which likely line up with the loan grades.

![Numerical feature distributions](figures/numerical_distributions.png)

**Approval rate by loan grade.** This is the strongest categorical signal. Grades A to C have target rates of about 5–14%, while grades D to G jump to about 59–82%.

![Approval rate by loan grade](figures/target_rate_by_loan_grade.png)

**Other categorical features.**
* `person_home_ownership`: renters have the highest rate (about 22%), compared with about 6% for mortgage holders and about 1% for owners.
* `cb_person_default_on_file`: applicants with a previous default on file have a rate of about 30%, compared with about 12% for those without one.
* `loan_intent`: debt consolidation, medical, and home improvement loans have the highest rates (about 17–19%), and venture loans have the lowest (about 9%).

| | |
|---|---|
| ![Approval rate by home ownership](figures/target_rate_by_person_home_ownership.png) | ![Approval rate by previous default](figures/target_rate_by_cb_person_default_on_file.png) |

![Approval rate by loan intent](figures/target_rate_by_loan_intent.png)

**Correlation heatmap.** Among the numerical features, `loan_percent_income` (0.38) and `loan_int_rate` (0.34) have the strongest correlation with the target, and `person_income` has a moderate negative correlation (-0.17). `person_age` and `cb_person_cred_hist_length` are highly correlated with each other (0.87) but show almost no direct correlation with the target.

![Correlation heatmap](figures/correlation_heatmap.png)

### Problem Formulation

* **Input:** 11 features per applicant. **Output:** probability that `loan_status = 1`.
* **Models:**
  * **Logistic Regression:** a simple, interpretable linear baseline (`C=1.0`, `liblinear` solver).
  * **Extra Trees:** 500 trees, `min_samples_leaf=2`, `max_features=0.9`.
  * **Random Forest:** 400 trees, `min_samples_leaf=2`, `max_features="sqrt"`.
  * **CatBoost:** chosen because it handles categorical features natively and performs strongly on mixed tabular data. Settings: up to 2,500 iterations, `learning_rate=0.04`, `depth=7`.
* **Loss / metric:** log loss (`Logloss`) for training, and ROC-AUC for evaluation and early stopping.

### Training

* **Software:** Python, pandas, NumPy, scikit-learn, CatBoost, matplotlib, and seaborn, run in Google Colab (CPU).
* **Duration:** the scikit-learn models train in seconds to a minute. CatBoost took about 2 minutes on the training split and about 2 minutes to refit on the full data.
* **Stopping criteria:** CatBoost used early stopping on validation ROC-AUC with a patience of 150 rounds. The best iteration was 1,584, and the model was trimmed to 1,585 trees. The final refit on all labeled data used the same number of iterations.
* **Difficulties:** blending CatBoost with the weaker Random Forest and Extra Trees lowered the AUC rather than raising it, so the blend was dropped in favor of CatBoost alone.

### Performance Comparison

* **Key metric:** ROC-AUC on the 20% validation split.

| Model | Validation ROC-AUC |
|---|---|
| **CatBoost** | **0.9559** |
| Random Forest | 0.9353 |
| Extra Trees | 0.9243 |
| Logistic Regression | 0.9046 |
| Blend: CatBoost + Random Forest | 0.9500 |
| Blend: CatBoost + Random Forest + Extra Trees | 0.9451 |

![Validation ROC-AUC comparison](figures/model_comparison.png)

![Validation ROC curves](figures/roc_curves.png)

CatBoost's ROC curve sits above the other models across almost all false positive rates, so its advantage holds at every threshold, not just one.
* Note: the same validation split was used for early stopping and for scoring, so the CatBoost score may be slightly optimistic.

### Conclusions

* Gradient boosting (CatBoost) clearly beat the linear baseline and the bagged tree ensembles on this data, improving ROC-AUC by about 0.05 over Logistic Regression.
* Handling categorical features natively worked well. In the EDA, `loan_grade`, `loan_percent_income`, `loan_int_rate`, and home ownership showed the clearest relationships with the target.
* Averaging a strong model with clearly weaker models hurt performance. Blending only helps when the models are of similar strength.

### Future Work

* Replace the single holdout split with 5-fold stratified cross-validation and average the test predictions across folds.
* Add LightGBM and XGBoost, then blend models of similar strength.
* Treat numerical columns as categorical features in CatBoost as well, a known trick for this dataset.
* Add the original credit-risk dataset that this competition's data was generated from.
* Cap unrealistic values and test engineered ratio features.

## How to Reproduce Results

* Download the data (see below), open the notebook in Google Colab, upload the three CSV files, and run all cells from top to bottom. The final cell downloads `submission.csv`, which can be uploaded on the competition's Submit Predictions page, and `figures.zip`, which holds every plot.
* To apply the model to new data with the same columns, run the notebook through the final refit step (cell 33). Then call `final_model.predict_proba(new_data)[:, 1]` after converting the categorical columns to strings, as the notebook does.

### Overview of Files in Repository

* `Kaggle_Loan_Approval_Prediction.ipynb`: the full workflow, covering data loading and validation, EDA, preprocessing pipelines, training and comparing the models, blending, the final refit, and writing the submission file.
* `figures/`: plots saved by the notebook and shown in this README.
* `README.md`: this file.
* `requirements.txt`: the Python packages needed.
* `.gitignore`: keeps the competition data and `submission.csv` out of the repo.

### Software Setup

* Required packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `catboost`.
* In Google Colab, everything is preinstalled except CatBoost, which the notebook installs in its first code cell with `%pip install catboost`.
* To run locally:

```bash
pip install -r requirements.txt
jupyter notebook Kaggle_Loan_Approval_Prediction.ipynb
```

### Data

* Download `train.csv`, `test.csv`, and `sample_submission.csv` from the [competition data page](https://www.kaggle.com/competitions/playground-series-s4e10/data). You need to join the competition first.
* In Colab, upload them to `/content`, or set `DATA_DIR` in the notebook. Locally, place them in the same folder as the notebook.
* No separate preprocessing step is needed. All preprocessing happens inside the notebook.

### Training

* Run sections 6 through 10 of the notebook. They split the data, build the preprocessing pipelines, and train Logistic Regression, Extra Trees, Random Forest, and CatBoost.
* Section 14 refits the selected model on all labeled data.

#### Performance Evaluation

* Sections 11 through 13 of the notebook print the validation ROC-AUC table, plot the ROC curves, and test the probability blends.

## Citations

* Walter Reade and Ashley Chow. Loan Approval Prediction. https://kaggle.com/competitions/playground-series-s4e10, 2024. Kaggle.
* Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A. "CatBoost: unbiased boosting with categorical features." *NeurIPS*, 2018.
* Pedregosa, F. et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12, 2011.
