# CONTRIBUTIONS

Aurélien Pichard, Tom Déhé-Cohen

We are a group of 2 students, so the pipeline is divided into 4 modules with 2 modules per student. Each module has one owner, who wrote the code and can explain every function, hyperparameter and library call in it. The other student reviewed it.

## Ownership table

| Module | Content | Files | Owner |
|---|---|---|---|
| M1. Data pipeline and analysis | Download and freezing of the Yahoo Finance data, Garman-Klass volatility, the 12 features, the two targets, quality checks, exploration and figures | notebooks 01 and 02, data/ | Aurélien |
| M2. Evaluation framework and classification baselines | Walk-forward split with a 5-day gap, regression and classification metrics, cost function, majority class and logistic regression baselines | src/evaluation.py, notebook 03 | Tom |
| M3. Regression models | Random walk and HAR baselines, linear, Ridge, Lasso, Random Forest, XGBoost, ensemble, one model per stock, feature selection, LSTM, final test with Diebold-Mariano test and block bootstrap | notebooks 04, 06 and 07 | Aurélien |
| M4. Spike detection models | Logistic regression, Naive Bayes, decision tree, Random Forest, XGBoost, imbalance strategies (class weights, SMOTE, undersampling), tuning, alert threshold, feature selection, final test with Diebold-Mariano test and block bootstrap | notebooks 05 and 08 | Tom |

## Human design and AI assistance by module

| Module | Designed and written by the owner | AI assistance (see PROMPT_LOG.md) |
|---|---|---|
| M1 | Choice of the stocks and of the data source, rejection of the Kaggle and Bloomberg datasets, feature engineering, spike definition, quality checks | Framing of the project: standard estimator (Garman-Klass) |
| M2 | Walk-forward split with the gap, metrics and cost function, baselines | Choice of the evaluation protocol and of the metrics |
| M3 | All the regression models, the tuning grids, feature selection, choice of the final model | Help to understand and implement the LSTM, the Diebold-Mariano test and the block bootstrap (with online tutorials for the LSTM and the Diebold-Mariano test, linked in the notebooks); check of the final test protocol |
| M4 | All the classification models, imbalance strategies, tuning, threshold, feature selection, final test | Understanding each hyperparameter and how to tune it |
| Reports and oral | Results, analysis and structure | Help to write and correct the reports (English, LaTeX structure), check of the numbers against the notebooks, slides and preparation of the oral |

## Shared work

- Project definition, choice of the dataset and of the baselines (week 1): both.
- Weekly reports and final report (report folder): both, each student wrote the part of his modules.
- Oral presentation: Aurélien presented M1, M3 and the evaluation protocol of M2 (walk-forward validation), Tom presented M4.
- AI governance files: each student wrote his own entries in PROMPT_LOG.md and AI_AUDIT.md.

## Workload

Each student owns 2 modules and one of the two tasks of the project (Aurélien: regression, Tom: classification), with the same structure: baselines, models, tuning, feature selection and a final test with the same statistical tests.
