import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import fetch_openml


def regret (actual, predicted):
    id = (np.argmin(predicted))
    # temp2 = actual[id]
    temp2 = np.mean(actual[predicted <= predicted[id] + 1e-9])
    reg = temp2 - np.min(actual)
    return reg

def mean(raw, actual, predicted):
    grouping = raw.iloc[12648:].groupby('group_id').indices
    gaps = []
    for i in grouping.values():
        reg = regret(actual[i], predicted[i])
        gaps.append(reg)

    return np.mean(gaps)