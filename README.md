# Lending Club Credit Risk Model

ML model predicting loan default risk on Lending Club 2016-2017 data.

## Data

The training data file (\lc_2016_2017.csv\, ~270MB) is not included in this repo.
Download the quarterly loan data from Lending Club's historical data archive or
Kaggle's Lending Club dataset, then place \lc_2016_2017.csv\ in the project root.

## Reproducibility

Trained artifacts (\lightgbm_model.pkl\, \preprocessor.pkl\) are included so
predictions can be run without retraining. To regenerate from scratch, run the
notebooks in this order:
1. \coding.ipynb\ ? data exploration and preprocessing
2. \lending_club_prediction.ipynb\ ? model training
3. \prediction_final_lending.ipynb\ ? inference on test set
