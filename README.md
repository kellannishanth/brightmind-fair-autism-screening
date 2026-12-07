# BrightMind: Fair AI for Autism Screening

A machine learning screening tool that is tested for fairness across groups. It gives a screening probability score. **It is not a clinical diagnosis.**

## Why this project
Many autism screening models only look at accuracy. This project also checks if the model works equally well for different genders, ethnic groups and countries, and tests ways to reduce the gaps.

## What it does
- Merges two public Kaggle autism screening datasets (adult and child) and turns both labels into one binary label (0 = no ASD, 1 = ASD)
- Cleans the data, treats outliers in age and score with the IQR method, and encodes categories with Label Encoding
- Splits data 80% train / 20% test (219 test rows)
- Balances classes with **SMOTE inside each cross-validation fold**, so the validation data stays real
- Tunes Decision Tree, Random Forest and XGBoost with RandomizedSearchCV, scored by **F1 for the ASD class**
- Chooses the final model by cross-validated F1 on the training data. **The test set is not used to choose the model.**
- Measures accuracy, precision, recall and false positive rate (FPR) for each gender, ethnicity and country
- Tests two fixes: **ethnicity-based resampling** (training data only) and **removing sensitive features** (gender, ethnicity, country)
- Shows the result in a Streamlit app (`app.py`)

## Results

**Final model:** XGBoost, chosen by cross-validated F1 on the training data.
**Test set:** 219 rows.

### Model comparison

| Model | Cross-validated F1 (training data) | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---|---|---|---|
| Decision Tree | 0.789 | 0.836 | 0.629 | 0.750 | 0.684 |
| Random Forest | 0.811 | 0.849 | 0.642 | 0.827 | 0.723 |
| XGBoost | **0.813** | 0.822 | 0.600 | 0.750 | 0.667 |

The three models are close. XGBoost won the cross-validation by a very small margin. On the test set, Random Forest scored highest, but the test set was not used to choose the model.

### Fairness check (final model)

| Setup | Accuracy | Precision | Recall | F1 | Gender recall gap | Gender FPR gap | Ethnicity recall gap | Ethnicity FPR gap | Country recall gap | Country FPR gap |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (all features) | 0.822 | 0.600 | 0.750 | 0.667 | 0.09 | 0.06 | 0.40 | 0.39 | 0.50 | 0.53 |
| Ethnicity resampling | 0.822 | 0.603 | 0.731 | 0.661 | 0.00 | 0.04 | 0.40 | 0.33 | 0.50 | 0.47 |
| Sensitive features removed | 0.804 | 0.567 | 0.731 | 0.639 | 0.11 | 0.07 | 0.27 | 0.35 | 0.50 | 0.50 |

Gap = best group minus worst group. Groups with fewer than 20 test rows are ignored.

### What the results show
- The baseline model works much less evenly across **ethnicity** and **country** (gaps of 0.39 to 0.53) than across **gender** (gaps of 0.06 to 0.09).
- **Ethnicity resampling** kept accuracy the same (0.822). It closed the gender recall gap (0.09 to 0.00) and made the ethnicity FPR gap a little smaller (0.39 to 0.33). The ethnicity recall gap stayed at 0.40.
- **Removing sensitive features** made the ethnicity recall gap smaller (0.40 to 0.27), but it cost about 2 points of accuracy and the gender gaps got slightly bigger.
- Neither fix removed the gaps. The country gaps stayed large in all setups.

## Limits
- This is a learning and research project. It must not replace a doctor.
- Precision is about 0.60, so about 4 in 10 positive screens are false alarms. A positive result would always need a proper clinical check.
- The test set is small (219 rows). Group gaps are based on a few groups with few rows each, so small changes may be noise.
- Questionnaire data only, no clinical records.

## Tech
Python · Pandas · NumPy · Scikit-learn · XGBoost · Imbalanced-learn (SMOTE) · Matplotlib · Seaborn · Streamlit

## How to run
```bash
git clone https://github.com/kellannishanth/brightmind-fair-autism-screening.git
cd brightmind-fair-autism-screening
pip install -r requirements.txt
```
1. Download the two datasets (links below) into this folder: `train.csv` and `Autism-Child-Data.csv`.
2. Run `brightmind_fair_ai_autism_screening.ipynb`. It creates `best_model.joblib` and `encoders.joblib`.
3. Start the app: `streamlit run app.py`

## Data
Two public Kaggle datasets: `train.csv` (autism screening, adults) and `Autism-Child-Data.csv` (autism screening, children). https://www.kaggle.com/datasets/umeradnaan/autism-screening, https://www.kaggle.com/datasets/uppulurimadhuri/dataset.

## Screenshot
![BrightMind Streamlit app](images/app-screenshot.png)
