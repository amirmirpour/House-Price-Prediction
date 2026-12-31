# House price prediction with regression and ensembles

I compared two ways to combine house price predictions: taking a weighted average and training a second model to combine the predictions. In the [saved notebook](Project.ipynb), stacking had a small advantage over weighted voting on the same 20% holdout split.

## Results

I trained the models on `log1p(SalePrice)`. The errors below are root mean squared errors (RMSE) on that log scale. Lower values indicate smaller errors.

| Model | Holdout RMSE |
|---|---:|
| Linear regression | 0.13269 |
| Weighted voting | 0.11840 |
| Stacking | 0.11652 |

I took the square root of the linear regression MSE recorded in the notebook so all three rows use the same metric. The stacked model also had an R² of 0.9141 on log prices.

### A limitation of this comparison

I fitted the preprocessing pipeline before splitting the labelled data. This let the holdout rows influence the imputation values, scaling statistics and category encodings. The scores are useful for exploring the models, but the holdout was not fully independent.

The gap between voting and stacking was only 0.00188 RMSE. To check whether it holds up, I would split the raw data first, fit preprocessing inside each cross-validation fold and reserve an untouched test set for the final comparison.

## How I built the models

I used scatter plots and box plots to explore how sale prices varied with living area, overall quality, garage capacity and other property features. I then handled numeric, ordered and unordered categorical features separately using a scikit-learn column transformer.

After fitting a linear baseline, I used grid search to tune Ridge, random forest, gradient boosting, XGBoost, LightGBM and CatBoost regressors.

- **Weighted voting:** I combined gradient boosting, XGBoost and Ridge predictions with weights of 2, 3 and 1, respectively.
- **Stacking:** I used the voting regressor as the final estimator. At this stage it learned from the base models’ predictions instead of the original property features.

## Notebook and data

Open [Project.ipynb](Project.ipynb) to inspect the plots, model configurations and saved results. The notebook reads [train.csv](train.csv) and [test.csv](test.csv) from the working directory.

The holdout scores above come from rows in `train.csv`. The separate `test.csv` contains the properties used for [submission.csv](submission.csv). I applied `expm1` to the stacked predictions to convert them back to the original price scale.
