import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.datasets import fetch_openml

from selection import regret
from selection import mean

raw = pd.read_csv("miller_ota_features.csv")
X = raw.filter(regex="^device_").to_numpy(dtype=float)
# X = raw.filter(regex="^device_|geom_").to_numpy(dtype=float)
y = raw["pex_1"].to_numpy(dtype=float)
y_2 = raw["pex_2"].to_numpy(dtype=float)
y_3 = raw["pex_3"].to_numpy(dtype=float)

# X = preprocessing.scale(X) #potential data leakage here

# split into training
X_train = X[:12648]
y_train = y[:12648]
y2_train = y_2[:12648]
y3_train = y_3[:12648]
X_test = X[12648:]
y_test = y[12648:]
y2_test = y_2[12648:]
y3_test = y_3[12648:]

fitting_value = 10418
x_fit = X_train[0:fitting_value]
y_fit = y_train[0:fitting_value]
y2_fit = y2_train[0:fitting_value]
y3_fit = y3_train[0:fitting_value]
x_validation = X_train[fitting_value:]
y_validation = y_train[fitting_value:]
y2_validation = y2_train[fitting_value:]
y3_validation = y3_train[fitting_value:]

scaler = preprocessing.StandardScaler()
X_fit = scaler.fit_transform(x_fit) #potential data leakage here
X_validation = scaler.transform(x_validation)
X_test = scaler.transform(X_test)
#move it down after the split to prevent that

#begin real code
np.ones(X_train.shape[0])

A = np.hstack([np.ones((X_train.shape[0], 1)), X_train])


def ridge(A, y, lamb):
    eye = np.eye(A.shape[1])
    eye[0, 0] = 0
    return np.linalg.inv((A.T @ A) + (lamb*eye)) @ A.T @ y
# print((A.T @ A).shape) eye is 14 identity matrix

# print(ridge(A, y_train, 100))

#making the real test
X_train = scaler.transform(X_train)
A_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])

# mse = (1/len(y_train)) * ((np.linalg.norm(y_train - (A_train @ theta), ord=2)) * (np.linalg.norm(y_train- (A_train @ theta), ord=2)))
# print(mse)

print("fitting value = ", fitting_value)

A_fit = np.hstack([np.ones((X_fit.shape[0], 1)), X_fit])
A_validation = np.hstack([np.ones((X_validation.shape[0], 1)), X_validation])

min_lamb = 0
best_mse = np.inf





print ("\npex_1:")
for lamb in np.logspace(-3, 3):
    theta = ridge(A_fit, y_fit, lamb)
    if (1/len(y_validation)) * ((np.linalg.norm(y_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y_validation- (A_validation @ theta), ord=2))) < best_mse:
        best_mse = (1/len(y_validation)) * (np.linalg.norm(y_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y_validation- (A_validation @ theta), ord=2))
        min_lamb = lamb

print("min_lamb = ", min_lamb)
print("best_mse = ", best_mse)

theta2 = ridge(A_train, y_train, min_lamb)

A_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
mse = (1/len(y_test)) * ((np.linalg.norm(y_test - (A_test @ theta2), ord=2)) * (np.linalg.norm(y_test- (A_test @ theta2), ord=2)))
print("mse = ", mse)
print ("rmse = ", np.sqrt(mse))
print ("mae = ", np.mean(np.abs(y_test-(A_test @ theta2))))

baseline_mse = np.mean((y_test-np.mean(y_train)) ** 2)
print ("baseline_mse = ", baseline_mse)
print ("baseline_rmse = ", np.sqrt(baseline_mse))
# print ("baseline_mae = ", np.mean(np.abs(y_test-(A_test @ theta2))))
print ("baseline_mae = ", np.mean(np.abs(y_test - np.mean(y_train))))

print ("regret = ", mean(raw, y_test, A_test @ theta2))



#reset
min_lamb = 0
best_mse = np.inf
#pex_2
print ("\npex_2:")
for lamb in np.logspace(-3, 3):
    theta = ridge(A_fit, y2_fit, lamb)
    if (1/len(y2_validation)) * ((np.linalg.norm(y2_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y2_validation- (A_validation @ theta), ord=2))) < best_mse:
        best_mse = (1/len(y2_validation)) * (np.linalg.norm(y2_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y2_validation- (A_validation @ theta), ord=2))
        min_lamb = lamb

print("min_lamb2 = ", min_lamb)
print("best_mse2 = ", best_mse)

theta2 = ridge(A_train, y2_train, min_lamb)

A_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
mse = (1/len(y2_test)) * ((np.linalg.norm(y2_test - (A_test @ theta2), ord=2)) * (np.linalg.norm(y2_test- (A_test @ theta2), ord=2)))
print("mse2 = ", mse)
print("rmse2 = ", np.sqrt(mse))
print ("mae2 = ", np.mean(np.abs(y2_test-(A_test @ theta2))))

baseline_mse = np.mean((y2_test-np.mean(y2_train)) ** 2)
print ("baseline_mse2 = ", baseline_mse)
print ("baseline_rmse2 = ", np.sqrt(baseline_mse))
print ("baseline_mae2 = ", np.mean(np.abs(y2_test - np.mean(y2_train))))

print ("regret2 = ", mean(raw, y2_test, A_test @ theta2))


#reset
min_lamb = 0
best_mse = np.inf
#pex_3
print ("\npex_3:")
for lamb in np.logspace(-3, 3):
    theta = ridge(A_fit, y3_fit, lamb)
    if (1/len(y3_validation)) * ((np.linalg.norm(y3_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y3_validation- (A_validation @ theta), ord=2))) < best_mse:
        best_mse = (1/len(y3_validation)) * (np.linalg.norm(y3_validation - (A_validation @ theta), ord=2)) * (np.linalg.norm(y3_validation- (A_validation @ theta), ord=2))
        min_lamb = lamb

print("min_lamb3 = ", min_lamb)
print("best_mse3 = ", best_mse)

theta2 = ridge(A_train, y3_train, min_lamb)

A_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
mse = (1/len(y3_test)) * ((np.linalg.norm(y3_test - (A_test @ theta2), ord=2)) * (np.linalg.norm(y3_test- (A_test @ theta2), ord=2)))
print("mse3 = ", mse)
print ("rmse3 = ", np.sqrt(mse))
print ("mae3 = ", np.mean(np.abs(y3_test-(A_test @ theta2))))

baseline_mse = np.mean((y3_test-np.mean(y3_train)) ** 2)
print ("baseline_mse = ", baseline_mse)
print ("baseline_rmse = ", np.sqrt(baseline_mse))
print ("baseline_mae = ", np.mean(np.abs(y3_test - np.mean(y3_train))))

print ("regret3 = ", mean(raw, y3_test, A_test @ theta2))

for actual in [y_test, y2_test, y3_test]:
    print ("baseline_reg = ", mean(raw, actual, np.zeros(len(actual))))