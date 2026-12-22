# AI_AUDIT

Aurélien Pichard, Tom Déhé-Cohen.

Most of our code (data preparation, models, tuning, feature selection) as well as the bulk of our notebook comments, weekly reports and presentation script were written by us. We used the AI mainly to frame the project, to implement the LSTM and the statistical tests (see PROMPT_LOG.md), to systematically review our code at each step to ensure we were progressing correctly, to get initial interpretations as a starting base (which we guided and corrected whenever it made mistakes), to help us correct and polish the English language and formatting/LaTeX layout of our comments, reports and script, and to build the PowerPoint slides. This is why most of the flaws below are in the AI's reviews, interpretations and conclusions, and not in large blocks of generated code.

This file lists concrete flaws we caught in the outputs of the AI assistant, with the root cause, the fix (before and after) and how we verified it. The AI made several mistakes, which is why we checked every output against our code and our notebook outputs before using it.

---

## Entry 1 (Aurélien): Wrong data leakage diagnosis on the LSTM pipeline

**AI output:** an AI review of our LSTM data preparation claimed that:

1. the target looks 22 days into the future, so the examples near the train/validation cut leak information and an embargo of 22 days is needed.
2. the code never filters the sequences with train_index and val_index.
3. concatenating the sequences of all the stocks in one list can mix two stocks in one window.

**Flaw:** the three claims are false. Following them would have changed a correct pipeline and added a useless embargo.

**Root cause:** the AI only saw one cell and guessed the rest. It confused the variable "horizon = 22", which is the length of the past window, with a forecast horizon.

**Verification:**

1. The target is the next day only: dataset\["target_log_vol"\] = np.log(dataset\["next_day_vol"\]), in the data preparation. The 5-day gap is enough for a one-day target.
2. The split is done just after the construction of the windows: train_lstm = np.isin(row_index, train_index).
3. The windows are built separately for each stock, so a window never mixes two stocks. We also checked that the dates are increasing within each of the 33 stocks.

**Fix:** no change to the code, because the pipeline was correct. To avoid the same confusion, the variable should be described as the length of the past window ("window" is a clearer name than "horizon").

---

## Entry 2 (Aurélien): Wrong reading of the Diebold-Mariano results

**AI output:** in the comment of the Diebold-Mariano table, the AI wrote that all the linear models beat HAR with p-values below 0.001.

**Flaw:** false for our final model. On QLIKE, the p-value of the linear regression per stock is 0.0020 (0.0003 to 0.0005 for the other linear models). A wrong p-value in a conclusion is a wrong statistical claim.

**Root cause:** the AI wrote a general sentence from the first rows of the table without checking each value.

**Before:** All the linear models beat HAR with p-values below 0.001.

**After (comment of the final test):** To say that a model beats HAR, we need both: a positive DM (the model makes smaller errors than HAR) and a p-value below 0.05. \[...\] For every model, the DM statistic is positive and the p-value is below 0.05, on both MSE and QLIKE.

**Verification:** the table of DM statistics and p-values of the final test.

---

## Entry 3 (Aurélien): Unsupported model comparison for the LSTM

**AI output:** after the LSTM experiment, the AI concluded that "the LSTM does not beat the models with 12 features".

**Flaw:** too general, and based on the wrong comparison. The LSTM is evaluated on 2019 only, so it must be compared with the other models on 2019, on both metrics. On 2019, its MSE is higher than our 12-feature models (0.1287 against 0.126 to 0.128), but its QLIKE (0.308) is better than XGBoost (0.311) and the Random Forest (0.312), and as good as the ensemble (0.308). (This comparison is not fully fair since the LSTM only uses the past volatility, while the other models use 12 features, so they have more information.)

**Root cause:** the conclusion used the MSE only, without the 2019 scores of the other models.

**Fix:** we compared the LSTM with the 2019 scores of every model on both metrics and rewrote the conclusion.

**After (comment of the LSTM results):** On 2019, all our models with 12 features have a lower MSE than the LSTM (0.126 to 0.128 against 0.1287). On QLIKE, the LSTM is close: better than XGBoost (0.311) and the Random Forest (0.312), as good as the ensemble (0.308) and just behind the linear models (0.307).

---

## Entry 4 (Tom): Wrong reading of the sign in the Diebold-Mariano comparison

**AI output:** when asked how to read the Diebold-Mariano test results, the AI wrote that "the final model is significantly different from four models, with p-values from 0.0001 to 0.03, so it is better than them".

**Flaw:** false. A small p-value only says that the difference is not due to chance. The sign says who is better. In our table, all the DM statistics are negative, so the four models are better than the final model on the cost.

**Root cause:** the AI read the p-values only and forgot the decision rule of our notebook: a model is better only if the DM is positive and the p-value is below 0.05.

**Before:** The final model is significantly different from four models, so it is better than them.

**After (comment of the classification test):** The final model is not better than the other models: all the DM statistics are negative. It is significantly worse than four of them: XGBoost, the logistic regression without tuning, Naive Bayes and the decision tree. It is not different from the Random Forest.

**Verification:** the table of DM statistics of the final model against the other models.

---

## Entry 5 (Tom): Final model said to beat the baseline on the cost

**AI output:** in the conclusion, the AI wrote that "the final model beats the HAR baseline on both the PR-AUC and the cost".

**Flaw:** true only for the PR-AUC (0.4259 against 0.3819). On the cost, the final model is slightly worse than the baseline (0.4537 against 0.4474), and the Diebold-Mariano test (p-value 0.64) and the bootstrap interval (which contains 0) show that there is no difference.

**Root cause:** the AI saw the cost of the final model for many thresholds in the threshold section, which we computed for information only, and it took the best value (0.396 at a threshold of 0.60), which is lower than the cost of the baseline (0.447). But the threshold used for the test is 0.50, chosen on the validation folds, and its cost is 0.454. The AI compared the baseline with a result that the final model does not have.

**Fix:** we compared the models only at their validation thresholds, as in the results table. We split the sentence by metric: a significant gain on the PR-AUC, no gain on the cost, but a cost 18.5% lower than a model that never alerts. We also wrote in the threshold section that the best threshold is given for information only and is not used.

**After (conclusion of the classification test):** On the cost, it does not beat the baseline (0.454 against 0.447), but it is 18.5% lower than the cost of never alerting.

**Verification:** the results table at the validation thresholds, the cost for each threshold (where 0.396 appears at 0.60), and the Diebold-Mariano and bootstrap results.
