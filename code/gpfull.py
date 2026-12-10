"""
Gaussian process regression with a full (non-diagonal) reference-label covariance.

Covariance of the observed, standardised labels:
    K_y = K_f(theta) + sigma_delta^2 I + Sigma_L
K_f   = a^2 * Matern52_ARD(X; l_1..l_d) + b^2 (X X^T + c^2)       (latent SOH function)
sigma_delta^2                                                     (learned discrepancy, white)
Sigma_L = diag(u_ind^2) + [u_com_i u_com_j if cell_i == cell_j]   (known label covariance)

Hyperparameters theta = log(a, l_1..l_d, b, c, sigma_delta) are set by maximising the
log marginal likelihood with analytic gradients (L-BFGS-B, several starts).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

S5 = np.sqrt(5.0)


def label_cov(u_ind, u_com, cells, full=True):
    S = np.diag(u_ind ** 2)
    if full:
        cells = np.asarray(cells, dtype=object)
        same = cells[:, None] == cells[None, :]
        S = S + np.where(same, np.outer(u_com, u_com), 0.0)
    else:
        S = S + np.diag(u_com ** 2)
    return S


class GPFull:
    def __init__(self, n_starts=4, seed=42, bounds=None, kernel="matern52"):
        self.n_starts = n_starts; self.seed = seed; self.kernel = kernel
        self.bounds = bounds

    # ---------------------------------------------------------------- kernel pieces
    def _kf(self, X1, X2, th, grad=False):
        d = X1.shape[1]
        a2 = np.exp(2 * th[0]); l = np.exp(th[1:1 + d]); b2 = np.exp(2 * th[1 + d]); c2 = np.exp(2 * th[2 + d])
        D2 = ((X1[:, None, :] - X2[None, :, :]) / l) ** 2          # n1 x n2 x d
        r = np.sqrt(np.maximum(D2.sum(-1), 1e-300))
        if self.kernel == "matern52":
            e = np.exp(-S5 * r); M = (1 + S5 * r + 5 * r ** 2 / 3) * e
        elif self.kernel == "matern32":
            e = np.exp(-np.sqrt(3) * r); M = (1 + np.sqrt(3) * r) * e
        else:  # rbf
            M = np.exp(-0.5 * r ** 2)
        lin = X1 @ X2.T + c2
        K = a2 * M + b2 * lin
        if not grad:
            return K
        G = [2 * a2 * M]
        if self.kernel == "matern52":
            base = a2 * (5.0 / 3.0) * (1 + S5 * r) * e
        elif self.kernel == "matern32":
            base = a2 * 3.0 * e
        else:
            base = a2 * M
        for k in range(d):
            G.append(base * D2[:, :, k])
        G.append(2 * b2 * lin); G.append(2 * b2 * c2 * np.ones_like(K))
        return K, G

    def _nlml(self, th, X, y, S):
        n, d = X.shape
        Kf, G = self._kf(X, X, th[:-1], grad=True)
        sd2 = np.exp(2 * th[-1])
        K = Kf + (sd2 + 1e-8) * np.eye(n) + S
        try:
            cf = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(th)
        al = cho_solve(cf, y)
        nl = 0.5 * y @ al + np.sum(np.log(np.diag(cf[0]))) + 0.5 * n * np.log(2 * np.pi)
        Kinv = cho_solve(cf, np.eye(n)); W = np.outer(al, al) - Kinv
        g = [-0.5 * np.sum(W * Gi) for Gi in G]
        g.append(-0.5 * np.trace(W) * 2 * sd2)
        return nl, np.array(g)

    def fit(self, X, y, S=None, theta=None, optimize=True):
        n, d = X.shape
        self.X = X; self.y = y; self.S = np.zeros((n, n)) if S is None else S
        bnds = [(np.log(1e-2), np.log(1e2))] + [(np.log(1e-2), np.log(1e3))] * d + \
               [(np.log(1e-3), np.log(1e1)), (np.log(1e-3), np.log(1e2)), (np.log(1e-4), np.log(3.0))]
        if theta is not None and not optimize:
            self.theta = np.asarray(theta, float)
        else:
            rng = np.random.default_rng(self.seed)
            starts = [np.r_[0.0, np.zeros(d), np.log(0.3), 0.0, np.log(0.2)] if theta is None else np.asarray(theta, float)]
            for _ in range(self.n_starts - 1):
                starts.append(np.array([rng.uniform(lo, hi) for lo, hi in bnds]))
            best = None
            for s0 in starts:
                r = minimize(self._nlml, s0, args=(X, y, self.S), jac=True, method="L-BFGS-B", bounds=bnds,
                             options=dict(maxiter=300))
                if best is None or r.fun < best.fun:
                    best = r
            self.theta = best.x; self.nlml_ = best.fun; self.converged_ = best.success
        Kf = self._kf(X, X, self.theta[:-1])
        self.sd2 = np.exp(2 * self.theta[-1])
        self.cf = cho_factor(Kf + (self.sd2 + 1e-8) * np.eye(n) + self.S, lower=True)
        self.alpha = cho_solve(self.cf, y)
        return self

    def predict(self, Xs):
        Ks = self._kf(Xs, self.X, self.theta[:-1])
        mu = Ks @ self.alpha
        v = cho_solve(self.cf, Ks.T)
        kss = np.diag(self._kf(Xs, Xs, self.theta[:-1]))
        var_lat = np.maximum(kss - np.sum(Ks * v.T, 1), 1e-12)
        return mu, var_lat, self.sd2
