# Forecasting Realized Volatility and Volatility Spikes with Machine Learning

Machine Learning project, ESILV (A4), Financial Engineering.
Team: Aurélien Pichard, Tom Déhé-Cohen.

## Project

We forecast the volatility of the next day for 33 large US stocks (3 per sector, 11 sectors) and try to detect volatility spikes one day in advance.

- **Task 1, regression:** predict the log volatility of day t+1 (Garman-Klass estimator).
- **Task 2, classification:** predict if day t+1 is a spike, i.e. if its volatility is above the 90th percentile of the stock's volatility over the last 252 trading days (about 11% of the days).

All features are known at the close of day t. The reference models are the HAR model (regression) and a logistic regression on the HAR features (classification).

## Data

- Source: Yahoo Finance, downloaded once with the `yfinance` library (33 stocks, the S&P 500 and the VIX, January 2005 to December 2025).
- `data/raw/yahoo_dataset.csv`: raw daily prices (184,905 rows, no missing values). The download code is at the top of `notebooks/01_data_preparation.ipynb` and is commented, so that we always work on the same frozen data.
- `data/processed/features.csv`: final dataset (166,023 rows, from December 30, 2005 to December 30, 2025): date, ticker, 12 features and 2 targets.

The data is shared only for this course. Yahoo Finance data is meant for personal and research use.

## Evaluation

- Development set: 2006 to 2019, with a walk-forward validation in 8 yearly folds (train on 2006-2011 and validate on 2012, ..., train on 2006-2018 and validate on 2019).
- A gap of 5 trading days between the training and the validation data, to avoid data leakage.
- Test set: 2020 to 2025, kept aside and used only once at the end of the project.
- Metrics: MSE and QLIKE (regression); PR-AUC, recall, precision, F1 and a cost of 5 per missed spike and 1 per false alert (classification).

## Repository structure

```
README.md
requirements.txt                  Python packages with pinned versions
data/
  raw/yahoo_dataset.csv           raw prices from Yahoo Finance
  processed/features.csv          final dataset (features and targets)
notebooks/
  01_data_preparation.ipynb       data preparation: volatility, features, targets
  02_data_analysis.ipynb          data analysis: missing values, distributions, extreme values, correlations
  03_evaluation_baselines.ipynb   walk-forward split and classification baselines (majority class, logistic regression)
  04_regression_baselines.ipynb   regression baselines (random walk, HAR)
  06_regression_models.ipynb      regression models (work in progress, week 3)
src/
  evaluation.py                   walk-forward split and evaluation metrics
report/
  ML_Project_week1_PICHARD_DEHE-COHEN.pdf   week 1 deliverable (project specification)
  ML_Project_week2_PICHARD_DEHE-COHEN.pdf   week 2 deliverable (data preparation and baseline)
  latex/                          LaTeX source and figures of the week 2 report
ai_governance/
  CONTRIBUTIONS.md                ownership of the 4 modules
  PROMPT_LOG.md                   main prompts used with AI tools
  AI_AUDIT.md                     errors found in AI outputs and how we fixed them
```

## How to run

1. Create a virtual environment and install the packages:
   ```
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
2. Open the notebooks with the `.venv` kernel and run them in this order:
   1. `01_data_preparation.ipynb` (creates `data/processed/features.csv`)
   2. `02_data_analysis.ipynb`
   3. `03_evaluation_baselines.ipynb`
   4. `04_regression_baselines.ipynb`

The notebooks use relative paths, so they must be run from the `notebooks/` folder. `features.csv` is already in the repository, so notebooks 02 to 04 can also be run directly.