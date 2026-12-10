# Explainable AI for Predicting COVID-19 Vaccine Hesitancy in Bangladesh

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/Vaccine-Hesitancy-Prediction/blob/main/Vaccine_Final.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet)

Machine-learning models that predict **which adults are hesitant about COVID-19 vaccination**, and **explain why**, using a
household survey from five districts of Bangladesh. The goal is to support targeted, evidence-based community interventions.

## Highlights

| | |
|---|---|
| **Data** | 5,391 adults in Habiganj, Tangail, Bagura, Natore and Bagerhat; 70 survey items |
| **Outcome** | Vaccine hesitancy: *rejection* or *not sure* about vaccination (7.7 % of respondents) |
| **Best model** | Tuned Random Forest, test **ROC-AUC 0.919** (95 % CI 0.885–0.947), PR-AUC 0.554, sensitivity 0.81 and specificity 0.87 |
| **Explainability** | SHAP (global and local), permutation importance, adjusted odds ratios |
| **Key drivers** | District, vaccination history (doses received), uncertainty about COVID-19, household income, age |

![Hesitancy by group](figures/hesitancy_by_group.png)

## Methods

1. **Data audit and codebook.** Missing values are mostly *structural*: women-only questions, and questions for vaccinated people only. They get an explicit "Not applicable" category instead of being dropped or filled with the mode.
2. **Exploratory analysis.** Hesitancy rates with 95 % CIs by group. χ² and Mann-Whitney tests with Benjamini-Hochberg correction, plus effect sizes (Cramér's V).
3. **Leak-free modelling pipeline.** Imputation, scaling, one-hot encoding and oversampling of the minority class are all fitted inside each training fold (`imblearn.Pipeline`). The test set (20 %, stratified) is used only once.
4. **Eight classifiers compared with stratified 5-fold CV**, on two feature sets (with and without vaccination history): Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, SVM, k-NN and Naive Bayes.
5. **Hyper-parameter tuning** (randomised search), **threshold selection** on out-of-fold predictions (Youden's J), **calibration** and **bootstrap CIs**.
6. **Explainability.** SHAP beeswarm, SHAP per survey item, a waterfall plot for one respondent, permutation importance, and a multivariable logistic regression with adjusted odds ratios.
7. **Fairness check.** Performance by sex and district.
8. **Secondary outcome.** Stopping after the first dose.

## Results

| Model (held-out test set) | ROC-AUC | PR-AUC | Sensitivity | Specificity |
|---|---|---|---|---|
| **Random Forest (tuned)** | **0.919** | **0.554** | 0.815 | 0.871 |
| XGBoost (tuned) | 0.901 | 0.506 | 0.815 | 0.850 |
| Gradient Boosting | 0.853 | 0.394 | 0.741 | 0.806 |
| Logistic Regression | 0.837 | 0.373 | 0.741 | 0.809 |

![ROC, precision-recall and confusion matrix](figures/roc_pr_confusion.png)

### What drives hesitancy?

![SHAP summary](figures/shap_summary.png)

![Adjusted odds ratios](figures/adjusted_odds_ratios.png)

- **District** matters most. Hesitancy is about 19 % in Bagerhat (adjusted OR 3.2) and about 1 % in Bagura (OR 0.28).
- **Vaccination history.** Three or more doses is protective (OR 0.30). Being unvaccinated is a strong risk marker (OR 7.0).
- **Uncertainty.** "Don't know" answers about COVID-19 items go with higher hesitancy.
- **Sex and education** show no clear independent effect.

The full discussion, limitations and the secondary analysis are at the end of the notebook.

## Repository contents

| File | Description |
|---|---|
| `Vaccine_Final.ipynb` | Complete, executed analysis notebook |
| `VaccineUptake.csv` | Survey dataset |
| `figures/` | Key figures used in this README |
| `requirements.txt` | Python dependencies |

## How to run

**Google Colab (recommended):** click the badge above, then choose *Runtime → Run all*. The notebook installs any missing
packages and loads the data from this repository. A full run takes about 10–15 minutes on a standard runtime.

**Locally:**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/Vaccine-Hesitancy-Prediction.git
cd Vaccine-Hesitancy-Prediction
pip install -r requirements.txt
jupyter notebook Vaccine_Final.ipynb
```

## Notes on the variables

The survey uses item codes (`_v1` … `_v72`). The notebook's codebook gives readable names where the answer options make the
meaning clear. Names marked *(inferred)* were deduced from the answer options and should be checked against the original questionnaire.

## Author

**Sadia Sultana**
