import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn import svm
from sklearn.kernel_ridge import KernelRidge
from sklearn import preprocessing
import matplotlib.pyplot as plt
from selection import regret
from selection import mean
# Load data from https://www.openml.org/d/554
# X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
#Scaled data has zero mean and unit variance
# X = preprocessing.scale(X)
raw = pd.read_csv("miller_ota_features.csv")
X = raw.filter(regex="^device_|geom_").to_numpy(dtype=float)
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
def perform_rbf(X_train, y_train, X_fit, y_fit, X_validation, y_validation, X_test, y_test):
    np.ones(X_train.shape[0])

    A = np.hstack([np.ones((X_train.shape[0], 1)), X_train])

    # calculation.fit(X_fit, y_fit)


    # Grid Search over all combinations of gamma and C
    # Parameter Grid
    gamma_grid = np.logspace(-5, -1, 5)
    C_grid = np.logspace(-3, 3, 10)
    Pe_train = np.zeros((len(gamma_grid), len(C_grid)))
    for i in range(0,len(gamma_grid)):
        for k in range(0,len(C_grid)):
            # clf= svm.SVC(C=C_grid[k],kernel='rbf',gamma = gamma_grid[i])
            calculation = KernelRidge(alpha = C_grid[k], kernel = 'rbf', gamma = gamma_grid[i], degree = 3, coef0 = 1, kernel_params=None)
            calculation.fit(X_fit,y_fit)
            predict = calculation.predict(X_validation)
            Pe = np.mean((y_validation - predict) ** 2)
            # Pe = 1 - calculation.score(X_hold,y_hold)
            print('gamma = %.10f, C = %.10f, Pe = %.10f'
            %(gamma_grid[i],C_grid[k],Pe))
            Pe_train[i,k] = Pe
    # validation error as a surface over the grid,
    # with gamma on the x-axis and C on the y-axis
    GG, CC = np.meshgrid(np.log10(gamma_grid), np.log10(C_grid))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(GG, CC, Pe_train.T, cmap='viridis')
    ax.set_xlabel('log10(gamma)')
    ax.set_ylabel('log10(C)')
    ax.set_zlabel('Pe')
    ax.set_title('probability of error on holdout set for RBF kernel')
    # plt.savefig('figs/hw3_rbf.png', dpi=150, bbox_inches='tight'
    # Find the best parameters
    i_best, k_best = np.unravel_index(np.argmin(Pe_train), Pe_train.shape)
    gamma_best = gamma_grid[i_best]
    C_best = C_grid[k_best]
    # Retrain with the entire training set
    calculation = KernelRidge(alpha = C_best, kernel = 'rbf', gamma = gamma_best, degree = 3, coef0 = 1, kernel_params=None)
    # Evaluate the performance on the testing data
    calculation.fit(scaler.transform(X_train), y_train)
    # Pe = 1 - calculation.score(X_test,y_test)
    predict = calculation.predict(X_test)

    mse = np.mean((y_test - predict) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_test-predict))

    # print('Kernel = rbf, C = %.4f, gamma = %.5f, Pe = %.4f'
    #     %(C_best,gamma_best,Pe))
    print('lambda = ', C_best)
    print('gamma = ', gamma_best)
    print('mse = ', mse)
    print('rmse = ', rmse)
    print('mae = ', mae)
    print ("regret = ", mean(raw, y_test, predict))

    # plt.show()

perform_rbf(X_train, y_train, X_fit, y_fit, X_validation, y_validation, X_test, y_test)
perform_rbf(X_train, y2_train, X_fit, y2_fit, X_validation, y2_validation, X_test, y2_test)
perform_rbf(X_train, y3_train, X_fit, y3_fit, X_validation, y3_validation, X_test, y3_test)