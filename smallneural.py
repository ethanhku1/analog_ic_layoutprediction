import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from selection import regret
from selection import mean


def relu(t):
    return np.maximum(t, 0.0)


def relu_prime(t):
    """relu'(t): 1 where t > 0, else 0."""
    return (t > 0).astype(float)


def loss(f, y):
    """Squared loss ||y - f||^2 of one training point."""
    return float(np.sum((y - f) ** 2))


# ---------------------------------------------------------------- part (i)
def forward(V, W, x):
    """Forward pass for one input x.
    Returns (a, z, f) with a = V x, z = relu(a), f = W z."""
    # TODO: your code here
    a = V @ x
    z = relu(a)
    f = W @ z
    return (a, z, f)
    raise NotImplementedError


# ---------------------------------------------------------------- part (ii)
def backward(W, x, y, a, z, f):
    """Backward pass for one point (x, y); a, z, f are from the forward pass.
    Returns (delta, dW, dV):
        delta = 2 (f - y)                        (h(t) = t, so h'(t) = 1)
        dW    = dloss/dW = delta z^T                    same shape as W
        dV    = dloss/dV = ((W^T delta) * relu'(a)) x^T  same shape as V
    np.outer(u, v) is u v^T, and * is the entry-wise product."""
    # TODO: your code here
    delta = 2*(f-y)
    dW = np.outer(delta, z)
    dV = np.outer((W.T @ delta) * relu_prime(a), x)
    return (delta, dW, dV)
    raise NotImplementedError


# ---------------------------------------------------------------- part (iii)
def sgd_step(V, W, dV, dW, tau):
    """One gradient step with step size tau. Returns the new (V, W)."""
    # TODO: your code here
    new_V = V - (tau * dV)
    new_W = W - (tau * dW)
    return (new_V, new_W)
    raise NotImplementedError


# ---------------------------------------------------------------- part (iv)
def predict(V, W, X):
    """f(x) for every row of X, as a length-n array (the forward pass for all
    points at once; W has one row, K = 1)."""
    return (relu(X @ V.T) @ W.T)


def train(X, y, M, tau, epochs, seed=6):
    """Train a network with M hidden units and K = 1 output by SGD.
    X: n x d array, one input per row;  y: n labels, +1 or -1.
    Returns V (M x d), W (1 x M) and the list of the mean squared loss over
    the training set after each epoch."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    V = rng.normal(0.0, np.sqrt(2.0 / d), (M, d))   # Kaiming initialization
    temp = y.shape[1]
    W = rng.normal(0.0, np.sqrt(2.0 / M), (temp, M))   # (Lecture 8)
    history = []
    for epoch in range(epochs):
        # TODO: your code here. One epoch of SGD:
        for i in rng.permutation(n):    # the training points in random order
            (a, z, f) = forward(V, W, X[i])
            (delta, dW, dV) = backward (W, X[i], y[i], a, z, f)
            # one SGD step on the point
            (V, W) = sgd_step (V, W, dV, dW, tau)
            #   (X[i], y[i]), using your three functions above
        #   then append the mean squared loss over the whole training set,
        history.append(np.mean((predict(V, W, X) - y) ** 2))
    return V, W, history
        # raise NotImplementedError
    


# ------------------------------------------------- provided: check, data, plots
def numerical_gradient(V, W, x, y, eps=1e-5):
    """Central finite differences of the loss with respect to every entry of V
    and of W: (loss(theta + eps) - loss(theta - eps)) / (2 eps). Two forward
    passes per weight. Returns [dV, dW]."""
    grads = []
    for P in (V, W):
        G = np.zeros_like(P)
        for idx in np.ndindex(*P.shape):
            old = P[idx]
            P[idx] = old + eps
            l_plus = loss(forward(V, W, x)[2], y)
            P[idx] = old - eps
            l_minus = loss(forward(V, W, x)[2], y)
            P[idx] = old
            G[idx] = (l_plus - l_minus) / (2 * eps)
        grads.append(G)
    return grads


def ring_data(n=30, seed=7):
    """2n points in R^2: n inside the unit disk (label +1) and n on a ring of
    radius 2.2 to 3 (label -1). The data of Discussion 9: no line separates
    the two classes."""
    rng = np.random.default_rng(seed)
    t_in, t_out = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    r_in, r_out = rng.uniform(0.0, 1.0, n), rng.uniform(2.2, 3.0, n)
    X = np.vstack([np.c_[r_in * np.cos(t_in), r_in * np.sin(t_in)],
                   np.c_[r_out * np.cos(t_out), r_out * np.sin(t_out)]])
    return X, np.r_[np.ones(n), -np.ones(n)]


def plot_net(ax, X, y, V, W, title):
    """Data, decision boundary f(x) = 0 (red) and the line v_m^T x~ = 0 of
    every hidden unit (gray, dashed). X holds the original 2-D points."""
    for label, marker, color in [(1, '+', 'tab:red'), (-1, '_', 'k')]:
        m = y == label
        ax.scatter(X[m, 0], X[m, 1], marker=marker, s=80, c=color,
                   linewidths=2, label=f'y = {label:+d}')
    lim = 3.6
    g = np.linspace(-lim, lim, 400)
    gx, gy = np.meshgrid(g, g)
    G = np.c_[gx.ravel(), gy.ravel(), np.ones(gx.size)]
    for v in V:
        ax.contour(gx, gy, (G @ v).reshape(gx.shape), levels=[0],
                   colors='gray', linestyles='--', linewidths=0.8)
    ax.contour(gx, gy, predict(V, W, G).reshape(gx.shape), levels=[0],
               colors='tab:red', linewidths=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.legend(loc='upper left', fontsize=8)


# the network and the training point of Discussion 10, Problem 3
V0 = np.array([[-1.0, 1.0], [1.0, -2.0], [0.0, 1.0]])    # M x d = 3 x 2
W0 = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, -1.0]])       # K x M = 2 x 3
x0 = np.array([1.0, 2.0])
y0 = np.array([2.0, 1.0])


def mat(A):
    """A matrix as an indented block of text."""
    return "    " + str(A).replace("\n", "\n    ")


def main():
    np.set_printoptions(precision=10, suppress=True)
    raw = pd.read_csv("miller_ota_features.csv")
    X = raw.filter(regex="^device_").to_numpy(dtype=float)
    # X = raw.filter(regex="^device_|geom_").to_numpy(dtype=float)
    y = raw[["pex_1", "pex_2", "pex_3"]].to_numpy(dtype=float)

    scaler = StandardScaler()
    scaler.fit(X[:10418])
    X = scaler.transform(X)

    yscaler = StandardScaler()
    yscaler.fit(y[:10418])
    y2 = yscaler.transform(y)

    X = np.c_[X, np.ones(len(X))]
    X_fit = X[:10418]
    y_fit = y2[:10418]
    X_validation = X[10418:12648]
    y_validation = y2[10418:12648]
    X_test = X[12648:]
    y_test = y[12648:]

    # m = 32
    # tau = 0.0005
    # epochs = 20
    # V, W, history = train(X_fit, y_fit, m, tau, epochs)
    min_lamb = 0
    best_mse = np.inf

    for m in [16, 32, 64]:
        for tau in [0.0001, 0.0005]:
            for epochs in [1, 5, 10, 20]:

                V, W, history = train(X_fit, y_fit, m, tau, epochs)
                prediction = predict(V, W, X_validation)
                mse = np.mean(((y_validation - prediction) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_m = m
                    best_tau = tau
                    best_epochs = epochs

    V, W, history = train(X[:12648], y2[:12648], best_m, best_tau, best_epochs)
    prediction = predict(V, W, X_test)
    prediction = yscaler.inverse_transform(prediction)
    mse = np.mean(((y_test - prediction) ** 2), axis = 0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_test - prediction), axis = 0)

    print ('mse = ', mse)
    print ('rmse = ', rmse)
    print ('mae = ', mae)
    print ("regret = ", mean(raw, y_test[:, 0], prediction[:, 0]))
    print ("regret2 = ", mean(raw, y_test[:, 1], prediction[:, 1]))
    print ("regret3 = ", mean(raw, y_test[:, 2], prediction[:, 2]))


    # try:
    #     run_parts()
    # except NotImplementedError:
    #     print("    not implemented yet -- stopping here")


def run_parts():
    # ---- (i)
    print("(i)  forward pass on the network of Discussion 10, Problem 3")
    a, z, f = forward(V0, W0, x0)
    print(f"    V x  = {a}")
    print(f"    z    = {z}")
    print(f"    f    = {f}")
    print(f"    loss = {loss(f, y0)}")
    print("    (Discussion 10: V x = (1, -3, 2), z = (1, 0, 2), f = (3, -1), loss 5)")

    # ---- (ii)
    print("(ii) backward pass")
    delta, dW, dV = backward(W0, x0, y0, a, z, f)
    print(f"    delta     = {delta}")
    print(f"    W^T delta = {W0.T @ delta}")
    print("    dloss/dW =\n" + mat(dW + 0.0))
    print("    dloss/dV =\n" + mat(dV + 0.0))
    dV_num, dW_num = numerical_gradient(V0.copy(), W0.copy(), x0, y0)
    errV, errW = np.abs(dV - dV_num).max(), np.abs(dW - dW_num).max()
    ok = "OK" if max(errV, errW) < 1e-6 else "WRONG"
    print(f"    gradient check (this network):       err {errV:.1e} (V), "
          f"{errW:.1e} (W)  {ok}")
    rng = np.random.default_rng(569)                  # a bigger random network
    V1, W1 = rng.normal(size=(5, 4)), rng.normal(size=(3, 5))
    x1, y1 = rng.normal(size=4), rng.normal(size=3)
    a1, z1, f1 = forward(V1, W1, x1)
    _, dW1, dV1 = backward(W1, x1, y1, a1, z1, f1)
    dV1_num, dW1_num = numerical_gradient(V1.copy(), W1.copy(), x1, y1)
    errV, errW = np.abs(dV1 - dV1_num).max(), np.abs(dW1 - dW1_num).max()
    ok = "OK" if max(errV, errW) < 1e-6 else "WRONG"
    print(f"    gradient check (random d=4,M=5,K=3): err {errV:.1e} (V), "
          f"{errW:.1e} (W)  {ok}")

    # ---- (iii)
    print("(iii) one SGD step from the weights of Discussion 10 (loss 5 before)")
    for tau in (0.05, 0.1, 0.2):
        V, W = sgd_step(V0.copy(), W0.copy(), dV, dW, tau)
        a2, _, f2 = forward(V, W, x0)
        print(f"    tau = {tau:<4}: V x = {a2}  f = {f2}  loss {loss(f2, y0):.4f}")

    # ---- (iv)
    X, y = ring_data()
    Xt = np.c_[X, np.ones(len(X))]        # append the constant 1: x~ = (x1, x2, 1)
    tau, epochs = 0.02, 300
    print(f"(iv) SGD on the disk-and-ring data ({len(X)} points): "
          f"tau = {tau}, {epochs} epochs")
    fig_loss, ax_loss = plt.subplots(figsize=(5, 3.2))
    fig_bnd, axes = plt.subplots(1, 2, figsize=(10, 5))
    for M, ax in zip((2, 8), axes):
        V, W, history = train(Xt, y, M, tau, epochs)
        err = np.mean(np.sign(predict(V, W, Xt)) != y)
        print(f"    M = {M}: loss {history[0]:.3f} (epoch 1) -> {history[-1]:.3f} "
              f"(epoch {epochs}), training error {err:.3f}")
        ax_loss.semilogy(history, label=f'M = {M}')
        plot_net(ax, X, y, V, W, f'M = {M} hidden units: training error {err:.2f}')
    ax_loss.set_xlabel('epoch')
    ax_loss.set_ylabel('training loss (MSE)')
    ax_loss.set_title(f'SGD, tau = {tau}')
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)
    for fig, name in [(fig_loss, 'twolayer_loss.png'),
                      (fig_bnd, 'twolayer_boundary.png')]:
        fig.savefig(name, dpi=160, bbox_inches='tight')
    print("    wrote twolayer_loss.png and twolayer_boundary.png")
    plt.show()


if __name__ == "__main__":
    main()