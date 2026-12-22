# PROMPT_LOG

Aurélien Pichard, Tom Déhé-Cohen.

## 1. How we used AI in this project

We used an AI assistant (mostly Claude) as an engineering accelerator, not as an autonomous data scientist. The table below lists every type of use.

| Use | Where | Who designed and checked it |
| --- | --- | --- |
| Project framing: what already exists in the literature, which baseline (HAR), which metrics (QLIKE, PR-AUC), how to split a financial time series | Week 1 specification, notebooks 03 and 04 | Choices made and implemented by us (shared framing, entry 1) |
| Choice and implementation of the statistical tests (Diebold-Mariano test, block bootstrap) | Notebooks 07 and 08 | AI explained the methods and drafted the code structure, we adapted it to our project |
| Implementation of the LSTM (algorithm outside the course) | Notebook 06 | We used an online tutorial and were helped by AI to understand and adapt it to our project |
| Other models (linear, Ridge, Lasso, trees, ensemble, classifiers, tuning, feature selection) | Notebooks 04, 05, 06 | Coded by us; AI used for occasional explanations and systematic code reviews at each step to ensure we were progressing correctly |
| Notebook comments and reports in LaTeX | Notebooks and "report/" folder | We wrote the bulk of the notebook comments, each weekly report, and the final report. For each part, we asked the AI for an initial interpretation as a starting base (which we guided and corrected whenever it made mistakes), and it helped us correct and polish the English language and formatting/LaTeX layout. |
| Oral presentation | Slides and script | We wrote the bulk of the presentation script, using the AI for an initial interpretation as a starting base (corrected by us when wrong) and for language/form proofreading. The AI built the PowerPoint slides from the content, results and figures we chose. |

## 2. Format of the entries

Following the course guideline (prompt decomposition, and Ruta et al., 2025), each entry shows:

* **v1**: our first, under-specified wording (translated from French).
* **why v1 is risky**: what an unconstrained answer could get wrong.
* **v2**: the constrained prompt, written with the structure asked in the guideline: data schema, task with the method named, leakage boundaries, statistical assumptions to verify, fallback if an assumption fails, checks and output format. It gathers in one prompt the constraints we gave during the conversation.
* **what we kept or changed**, and **where it is verified** in the code.

---

## Entry 1 (Aurélien): Project framing, baseline, metrics and evaluation protocol

Guideline topics: model selection and metric choice, data leakage prevention.

**v1:** "We want to forecast stock volatility with machine learning. What should we do?"

**Why v1 is risky:** no data, no target, no constraint. A generic answer proposes a random train/test split and the accuracy or the R² as metric, which are wrong for a financial time series and for a rare event. It also does not say what already exists, so we cannot know if our models are any good.

**v2:**

**Data schema:** daily prices from Yahoo Finance (open, high, low, close, volume) for 33 large US stocks (3 per GICS sector), the S&P 500 and the VIX, 2005 to 2025; one row per stock and per day after reshaping.\
**Task:** (1) summarize what already exists to forecast next-day volatility and which model is the standard benchmark in finance; (2) propose a regression target (next-day volatility) and a classification target (volatility spike); (3) propose a baseline and metrics for each task.\
**Leakage boundaries:** every feature must be known at the close of day t and the target is day t+1; the split must respect time (no shuffling) and keep all the stocks of a same day on the same side; explain how to handle the fact that the target of the last training day falls in the validation period.\
**Statistical points to check:** the distribution of the target (skewness), the class imbalance of the spikes, the dependence between the stocks of a same day.\
**Fallback:** if spikes are rare, propose a metric made for imbalanced data instead of the accuracy.\
**Output format:** a short list of options with one reference for each, so that we choose ourselves.

**What we kept or changed:** HAR (Corsi, 2009) as regression baseline and a logistic regression on the HAR terms as classification baseline; the Garman-Klass estimator; the QLIKE loss (Patton, 2011) with the MSE as metrics for the regression; the PR-AUC instead of the accuracy for the classification; a walk-forward validation split by date. We designed ourselves the spike definition (90th percentile of the stock's last 252 days/trading year), the cost of 5 for a missed spike against 1 for a false alert, and the gap of 5 trading days between train set and validation set.

**Verification:** notebook 02 (skewness 5.09 to 0.55, spike rate 11.3%), src/evaluation.py (walk-forward split with the gap), notebooks 03 and 04 (baselines), week 1 report.

---

## Entry 2 (Aurélien): Statistical test for the final comparison, with a fallback

Guideline topic: statistical test selection and assumption checking.

**v1:** "How do I know if my model is better than HAR on the test set?"

**Why v1 is risky:** a standard answer is a paired t-test on the 49,731 test rows. It assumes independent observations, which is false here: the 33 stocks of a day move together, and volatility comes in clusters, so nearby days look alike. The test would be far too optimistic.

**v2:**

**Data schema:** test set 2020 to 2025, 49,731 rows = 1,507 days x 33 stocks, columns: date, ticker and target_log_vol, plus the forecasts of HAR and of each model (in log volatility).\
**Task:** explain how to implement the Diebold-Mariano test to compare each model with HAR, for two losses: the squared error on the log volatility and the QLIKE on the variance. Follow this reference: https://complex-systems-ai.com/prediction-forecasting/diebold-mariano/ \
**Assumptions to verify:** (1) dependence between stocks: average the loss difference over the 33 stocks of each day first; (2) autocorrelation of the daily differences: include the autocovariances up to h-1 lags, with h = n^(1/3) + 1; (3) the normal approximation needs enough days: check n.\
**Fallback:** if the normal approximation is doubtful (for example for the 0/1/5 cost loss of the classification), add a method without distribution assumption: a moving block bootstrap with blocks of 22 days, 1,000 resamples, seed 42, and the 2.5% and 97.5% quantiles as 95% confidence interval.\
**Leakage boundaries:** the models are already trained on 2006-2019; nothing is chosen or refitted with the test set or with the bootstrap.\
**Decision rule and output:** a model beats HAR only if DM > 0 AND p-value < 0.05; give the formula, then the simplest code with explicit loops (no black-box function), then how to read the result.

**What we kept or changed:** the daily averaging, the autocovariance correction, the decision rule and the block bootstrap as second method. We rewrote the code with explicit loops so that we can explain each line. We reused the same functions for the classification with the cost loss and computed the bootstrap on the PR-AUC.

**Verification:** notebook 07 (Diebold-Mariano and bootstrap), notebook 08. Both methods give the same conclusion for every model.

---

## Entry 3 (Aurélien): LSTM, the algorithm outside the course

Guideline topics: model selection, data leakage prevention.

**v1:** "Explain and implement an LSTM to forecast volatility with our data."

**Why v1 is risky:** a generic LSTM example works on one series with a split by position. Applied to our table, it could build windows that mix two stocks, split by row instead of by date, or standardize with the mean of the whole dataset, which leaks validation information into the training. It also gives compact code that we could not defend at the oral.

**v2:**

**Data schema:** features.csv, one row per stock and per day, sorted by ticker then date. Columns: date, ticker, log_vol_d, ..., target_log_vol, where target_log_vol is the log volatility of day t+1. Development set 2006 to 2019.\
**Task:** explain how to implement an LSTM in PyTorch and give the code structure: one LSTM layer (hidden size 32), then a linear layer on the memory after the last day; MSE loss, Adam optimizer, mini-batches of 256, 10 epochs. Input: only log_vol_d over the last 22 days, so that the LSTM has the same information as HAR. Structure from this tutorial: https://machinelearningmastery.com/lstm-for-time-series-prediction-in-pytorch/ \
**Leakage boundaries:** build the windows stock by stock (no window mixes two stocks), keep the row number of the last day of each window and split with our walk-forward fold: folds\[-1\] (train 2006-2018, validation 2019, 5-day gap). Compute the mean and standard deviation of the standardization on the training windows only, do not touch the test set.\
**Assumptions and checks:** explain why the inputs must be standardized (saturation of the gates), print the shapes of the tensors, transform the predictions back to the log volatility scale before computing the MSE and QLIKE, compare with HAR trained on the same fold.\
**Fallback:** if training on the 8 folds is too long, we will evaluate on the last fold only and report it as a limit.\
**Output format:** code structure with explicit loops, clear names, one comment per important line, find a paper that compares an LSTM with HAR.

**What we kept or changed:** the window construction with row_index and np.isin, the standardization with the training statistics, the evaluation on one fold (reported as a limit). We read the proposed paper ourselves before citing it: Rodikov and Antulov-Fantulin (2022), "Can LSTM outperform volatility-econometric models?".

**Verification:** notebook 06. The LSTM beats HAR on 2019 (MSE 0.1287 against 0.1305) but not our models with 12 features, so it was not selected for the test.

---

## Entry 4 (Tom): Hyperparameter tuning and threshold choice on the validation folds only

Guideline topics: model selection and metric choice, data leakage prevention.

**v1:** "How do I find the best hyperparameters and the best threshold for my spike classifier?"

**Why v1 is risky:** a generic answer proposes GridSearchCV with the default cv=5, the accuracy or the F1 as score, and a threshold of 0.5 or the one that maximizes the F1 on the test set. The default folds do not respect the order of the dates, so they mix the past and the future, split the stocks of a same day and ignore the gap of 5 days. With 11% of spikes, the accuracy gives 89% to a model that never alerts. A threshold chosen on the test set would make the final evaluation meaningless.

**v2:**

**Data schema:** features.csv, one row per stock and per day. Columns: date, ticker, the 12 features known at the close of day t and target_spike (spike on day t+1, bool). Development set 2006 to 2019, cut by walk_forward_splits into 8 walk-forward folds. The test set 2020 to 2025 is not used in this step.\
**Task:** (1) explain how to tune each model with GridSearchCV, with the PR-AUC (scoring="average_precision") as score instead of the accuracy: logistic regression, decision tree, Random Forest and XGBoost (explain what each parameter does and give its usual values to be tested) (2) once the settings are chosen, choose the alert threshold of each model on the validation predictions only: for each threshold from 0.05 to 0.90 by steps of 0.05, compute the cost (5 for a missed spike, 1 for a false alert) and keep the lowest.\
**Leakage boundaries:** cv must be the list of (train, validation) index pairs of our folds, not an integer. The scaler and the random undersampling must be inside an imblearn Pipeline, so that they are fitted on the training part of each fold only. The threshold is chosen on the validation predictions, never on the training predictions and never on the test set.\
**Assumptions and checks:** the PR-AUC does not depend on the threshold, so the settings are chosen first and the threshold second. Check that the best value of each setting is not at the border of its grid and compare the differences between settings with the standard deviation between the folds.\
**Fallback:** if the best value is at the border of its grid, extend the grid; if two settings differ by less than the standard deviation between the folds, keep the simplest one.\
**Output format:** the code structure with explicit loops for the threshold search, and how to read the results.

**What we kept or changed:** the average precision as score, and the threshold chosen with the cost in a separate step after the grid search. We wrote the threshold loop ourselves, put the scaler and the undersampling inside an imblearn Pipeline, and chose one threshold per model.

**Verification:** notebook 05 (grid search and thresholds), notebook 08 (settings and thresholds written as fixed values, the test set only evaluates them).
