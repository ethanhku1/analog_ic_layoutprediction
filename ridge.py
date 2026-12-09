import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import fetch_openml

raw = pd.read_csv("miller_ota_features.csv")
X = raw.iloc[:, :13].to_numpy(dtype=float)
y = raw["medv"].to_numpy(dtype=float)

X = preprocessing.scale(X)

# split into training
X_train = X[1:12639]
y_train = y[1:12639]
X_test = X[12640:]
y_test = y[12640:]


#begin real code
np.ones(X_train.shape[0])

A = np.hstack([np.ones((X_train.shape[0], 1)), X_train])


def ridge(A, y, lamb):
    eye = np.eye(14)
    return np.linalg.inv((A.T @ A) + (lamb*eye)) @ A.T @ y
# print((A.T @ A).shape) eye is 14 identity matrix

# print(ridge(A, y_train, 100))

#making the real test
A_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])

# mse = (1/len(y_train)) * ((np.linalg.norm(y_train - (A_train @ theta), ord=2)) * (np.linalg.norm(y_train- (A_train @ theta), ord=2)))
# print(mse)

fitting_value = 10409 #typical is 80/20 split
x_fit = X_train[0:fitting_value]
y_fit = y_train[0:fitting_value]
x_validation = X_train[fitting_value:]
y_validation = y_train[fitting_value:]
print("fitting value = ", fitting_value)

A_fit = np.hstack([np.ones((x_fit.shape[0], 1)), x_fit])
A_validation = np.hstack([np.ones((x_validation.shape[0], 1)), x_validation])

min_lamb = 0
best_mse = np.inf

for lamb in np.logspace(-3, 3):
    theta = ridge(A_fit, y_fit, lamb)
    if (1/len(y_validation)) * ((np.linalg.norm(y_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y_validation- (A_validation @ theta), ord=2))) < best_mse:
        best_mse = (1/len(y_validation)) * (np.linalg.norm(y_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y_validation- (A_validation @ theta), ord=2))
        min_lamb = lamb

print(min_lamb, best_mse)

theta2 = ridge(A_train, y_train, min_lamb)

A_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
mse = (1/len(y_test)) * ((np.linalg.norm(y_test - (A_test @ theta2), ord=2)) * (np.linalg.norm(y_test- (A_test @ theta2), ord=2)))
print(mse)