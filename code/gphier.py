"""
Gaussian process with a per-cell random offset (hierarchical GP), revision 2.

Covariance of the observed, standardised labels of the training cells:
    K_y = K_f(theta) + sigma_c^2 B + sigma_delta^2 I + Sigma_L,     B_ij = [cell_i == cell_j]
sigma_c^2 B is a cell-level random offset: every cell is allowed a constant departure from the
common SOH function f.  For a cell that is not in the training set the offset is unknown and
independent of the training offsets, so its predictive variance is
    var = s_f^2 + sigma_c^2 + sigma_delta^2 + u_label^2.
Hyperparameters theta = [kernel params of GPFull..., log sigma_c, log sigma_delta].
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from gpfull import GPFull


class GPHier(GPFull):
    def _nlml(self, th, X, y, S):
        n = X.shape[0]
        Kf, G = self._kf(X, X, th[:-2], grad=True)
        sc2 = np.exp(2 * th[-2]); sd2 = np.exp(2 * th[-1])
        K = Kf + sc2 * self.B + (sd2 + 1e-8) * np.eye(n) + S
        try:
            cf = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(th)
        al = cho_solve(cf, y)
        nl = 0.5 * y @ al + np.sum(np.log(np.diag(cf[0]))) + 0.5 * n * np.log(2 * np.pi)
        Kinv = cho_solve(cf, np.eye(n)); W = np.outer(al, al) - Kinv
        g = [-0.5 * np.sum(W * Gi) for Gi in G]
        g.append(-0.5 * np.sum(W * self.B) * 2 * sc2)
        g.append(-0.5 * np.trace(W) * 2 * sd2)
        return nl, np.array(g)

    def fit(self, X, y, S=None, cells=None, theta=None, optimize=True):
        n, d = X.shape
        self.X = X; self.y = y; self.S = np.zeros((n, n)) if S is None else S
        cells = np.asarray(cells, dtype=object); self.B = (cells[:, None] == cells[None, :]).astype(float)
        bnds = [(np.log(1e-2), np.log(1e2))] + [(np.log(1e-2), np.log(1e3))] * d + \
               [(np.log(1e-3), np.log(1e1)), (np.log(1e-3), np.log(1e2)), (np.log(1e-3), np.log(3.0)), (np.log(1e-4), np.log(3.0))]
        if theta is not None and not optimize:
            self.theta = np.asarray(theta, float)
        else:
            rng = np.random.default_rng(self.seed)
            starts = [np.r_[0.0, np.zeros(d), np.log(0.3), 0.0, np.log(0.2), np.log(0.2)] if theta is None else np.asarray(theta, float)]
            for _ in range(self.n_starts - 1):
                starts.append(np.array([rng.uniform(lo, hi) for lo, hi in bnds]))
            best = None
            for s0 in starts:
                r = minimize(self._nlml, s0, args=(X, y, self.S), jac=True, method="L-BFGS-B", bounds=bnds,
                             options=dict(maxiter=300))
                if best is None or r.fun < best.fun:
                    best = r
            self.theta = best.x; self.nlml_ = best.fun; self.converged_ = best.success
        Kf = self._kf(X, X, self.theta[:-2])
        self.sc2 = np.exp(2 * self.theta[-2]); self.sd2 = np.exp(2 * self.theta[-1])
        self.cf = cho_factor(Kf + self.sc2 * self.B + (self.sd2 + 1e-8) * np.eye(n) + self.S, lower=True)
        self.alpha = cho_solve(self.cf, y)
        return self

    def predict(self, Xs):
        """Prediction for a cell not in the training set: no covariance through the offset term."""
        Ks = self._kf(Xs, self.X, self.theta[:-2])
        mu = Ks @ self.alpha
        v = cho_solve(self.cf, Ks.T)
        kss = np.diag(self._kf(Xs, Xs, self.theta[:-2]))
        var_lat = np.maximum(kss - np.sum(Ks * v.T, 1), 1e-12)
        return mu, var_lat, self.sd2, self.sc2
