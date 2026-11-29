import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    accuracy_score)

# walk forward splits: 
# exemple: fold 1: train set: 2006-2012 (minus last 5 trading days) validation set: 2013
#          fold 2: train set: 2006-2013 (minus last 5 trading days) validation set: 2014
#          ...
def walk_forward_splits(dates, first_val_year=2012, last_val_year=2019, gap=5):
    trading_days = list(pd.Series(dates.unique()).sort_values())

    splits = []
    for year in range(first_val_year, last_val_year + 1):
        pos = 0
        for i in range(len(trading_days)):
            if trading_days[i].year == year:
                pos = i
                break

        # 5 days gap between train and validation set to avoid data leakage
        last_train_day = trading_days[pos - (gap + 1)]
        train_index = []
        val_index = []

        for row_number, date in dates.items():
            if date <= last_train_day:
                train_index.append(row_number)
            elif date.year == year:
                val_index.append(row_number)
        splits.append((train_index, val_index))

    return splits


# Compute MSE and QLIKE between true and predicted log-volatility.
# y_true and y_pred are log of volatility, so the variance is
# exp(2 * log_vol)
def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mse = mean_squared_error(y_true, y_pred)
    sigma2 = np.exp(2 * y_true)
    h = np.exp(2 * y_pred)
    h = np.maximum(h, 1e-12)
    ratio = sigma2 / h
    qlike = np.mean(ratio - np.log(ratio) - 1)

    return {
        "MSE": mse,
        "QLIKE": qlike,
    }


# Compute classification metrics for the volatility spike detection.
# proba : predicted probabilities of a spike (class 1).
# threshold : probability above which we predict a spike.
# c_fn : cost of a missed spike (false negative).
# c_fp : cost of a false alarm (false positive).
def classification_metrics(y_true, proba, threshold=0.5, c_fn=5, c_fp=1):
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)

    y_pred = []
    for p in proba:
        if p >= threshold:
            y_pred.append(1)
        else:
            y_pred.append(0)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    pr_auc = average_precision_score(y_true, proba)
    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cost = c_fn * fn + c_fp * fp
    accuracy = accuracy_score(y_true, y_pred)

    return {
        "PR_AUC": pr_auc,
        "Recall": recall,
        "Precision": precision,
        "F1": f1,
        "Cost": cost,
        "Accuracy": accuracy,
        "FN": fn,
        "FP": fp,
    }