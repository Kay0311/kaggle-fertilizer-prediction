# 🌱 Fertilizer Prediction — Kaggle Playground Series S5E6

Predict the top-3 most suitable fertilizers given weather, soil, 
and crop conditions.

**Competition:** Kaggle Playground Series S5E6  
**Metric:** MAP@3 (Mean Average Precision @ 3)  

## Approach

- **EDA:** Distribution analysis, correlation heatmap, class balance check
- **Feature Engineering:** Quantile binning · PCA components · 
  L2 distance to per-class centroids
- **External Data:** Original Fertilizer Prediction dataset augmented 3×
- **Model:** 2-layer stacking ensemble
  - Layer 1: XGBoost + LightGBM (5-fold CV with OOF predictions)
  - Layer 2: LightGBM meta-model trained on stacked OOF probabilities
- **Validation:** StratifiedKFold (5 folds), no data leakage between layers


## Tech Stack

`Python` `XGBoost` `LightGBM` `scikit-learn` `pandas` `seaborn`

## How to Run

1. Add datasets on Kaggle:
   - [Playground Series S5E6](https://kaggle.com/competitions/playground-series-s5e6)
   - [Fertilizer Prediction](https://kaggle.com/datasets/irakozekelly/fertilizer-prediction)
2. Run all cells top to bottom
3. Submit `submission.csv`
