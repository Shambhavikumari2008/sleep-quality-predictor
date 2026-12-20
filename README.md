# Sleep & Activity Pattern Predictor

Tier 1 (ML Fundamentals) project. The goal is to predict a person's
**Quality of Sleep** (1-10 self-rated score) from lifestyle and health features.

## Dataset
[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset)
(Kaggle). It is synthetic, with 374 rows and 13 columns.

## Approach
1. **Cleaning:** merged inconsistent labels ("Normal" / "Normal Weight"), treated
   "None" in Sleep Disorder as a real category (not missing data), split Blood
   Pressure into Systolic and Diastolic, and dropped Person ID.
2. **Duplicates:** 242 of 374 rows were duplicates. Keeping them inflated the
   test score (R² 0.983 vs 0.939) because of train/test leakage, so they were
   removed, leaving 132 rows.
3. **EDA:** correlation heatmap, boxplots and distributions. Sleep Duration
   and Stress Level are the strongest predictors.
4. **Preprocessing:** scaling for numeric features and one-hot encoding for
   categorical features, inside a scikit-learn Pipeline.
5. **Models:** Baseline (mean), Linear Regression, Ridge, Random Forest and
   Gradient Boosting, compared with 5-fold cross-validation.
6. **Evaluation:** MAE, RMSE and R², plus permutation importance.

## Results
| Model | Test R² | Test MAE |
|---|---|---|
| Baseline (mean) | -0.005 | 1.11 |
| Linear Regression | 0.939 | 0.20 |
| Random Forest (best in CV) | 0.941 | 0.09 |

## Limitations
- The data is synthetic, so real-world performance may differ.
- Only 132 unique rows remain after de-duplication, so scores are uncertain.
- Correlation is not causation.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook sleep_quality_predictor.ipynb
```
Keep the CSV in the same folder as the notebook.
