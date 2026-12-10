"""
Revision-2 analyses (single-author SOH paper).

1. Hierarchical GP (per-cell random offset) under leave-one-battery-out validation.
2. Synthetic label-noise experiment: known extra label noise, independent and per-cell common,
   is added to the training and test labels; estimators are scored against the original labels.
3. Monte Carlo propagation with the GP hyperparameters re-estimated in every draw.
"""
import numpy as np
import pandas as pd
from scipy import stats as ss
from gpfull import GPFull, label_cov
from gphier import GPHier
from p3_pipeline import prep, _apply_single, SEED, Z90

MODELS = ("free", "diag", "full", "hier")


def _S(tr, up, ys, mode, extra=(0.0, 0.0)):
    """Label covariance of the training labels in standardised units: budget + optional synthetic part."""
    i_, c_ = up(tr.soh.values)
    i_ = _apply_single(i_, tr)
    full = mode in ("full", "hier")
    S = label_cov(i_ / ys, c_ / ys, tr.cell.values, full=full)
    sa, sc = extra
    if sa > 0 or sc > 0:
        n = len(tr)
        S = S + label_cov(np.full(n, sa / ys), np.full(n, sc / ys), tr.cell.values, full=full)
    return S


def gp_any(tr, te, feats, up, mode, y_tr=None, theta=None, optimize=True, n_starts=4, extra=(0.0, 0.0), kernel="matern52"):
    """Fit one GP variant on the training cells and predict the held-out cell (pp units).
    Returns the model and a dict with mu, s_lat, s_disc, s_cell (offset), s_lab (budget + synthetic)."""
    Xtr, Xte = prep(tr, te, feats)
    yraw = tr.soh.values if y_tr is None else np.asarray(y_tr, float)
    ym, ys = yraw.mean(), yraw.std(); y = (yraw - ym) / ys
    S = None if mode == "free" else _S(tr, up, ys, mode, extra)
    if mode == "hier":
        g = GPHier(n_starts=n_starts, seed=SEED, kernel=kernel).fit(Xtr, y, S, cells=tr.cell.values, theta=theta, optimize=optimize)
        mu, vl, sd2, sc2 = g.predict(Xte)
    else:
        g = GPFull(n_starts=n_starts, seed=SEED, kernel=kernel).fit(Xtr, y, S, theta=theta, optimize=optimize)
        mu, vl, sd2 = g.predict(Xte); sc2 = 0.0
    if mode == "free":
        slab = np.zeros(len(te))
    else:
        il, cl = up(te.soh.values); il = _apply_single(il, te); sa, sc = extra
        slab = np.sqrt(il ** 2 + cl ** 2 + sa ** 2 + sc ** 2)
    return g, dict(mu=mu * ys + ym, s_lat=np.sqrt(vl) * ys, s_disc=np.full(len(te), np.sqrt(sd2) * ys),
                   s_cell=np.full(len(te), np.sqrt(sc2) * ys), s_lab=slab)


def total_sd(d):
    return np.sqrt(d["s_lat"] ** 2 + d["s_disc"] ** 2 + d["s_cell"] ** 2 + d["s_lab"] ** 2)


def lobo_hier(df, feats, up, n_starts=4):
    out, thetas = [], {}
    for c in sorted(df.cell.unique()):
        tr = df[df.cell != c]; te = df[df.cell == c]
        g, d = gp_any(tr, te, feats, up, "hier", n_starts=n_starts)
        thetas[c] = g.theta
        out.append(pd.DataFrame(dict(cell=c, y=te.soh.values, sd=total_sd(d), **d)))
    return pd.concat(out, ignore_index=True), thetas


def recal_hier(df, feats, up, pred, thetas, B=500, optimize=True, n_starts=4):
    """Cross-cell variance recalibration for the hierarchical GP.
    Re-optimizes hyperparameters in each inner fold when at least two training cells remain."""
    out, scales = [], {}
    for c in sorted(df.cell.unique()):
        tr = df[df.cell != c]; zs = []
        for ci in tr.cell.unique():
            a = tr[tr.cell != ci]; b = tr[tr.cell == ci]
            if a.cell.nunique() < 2:
                # one training cell left: the offset variance is not identifiable; keep outer hyperparameters fixed
                th_in, opt_in = thetas[c], False
            else:
                th_in, opt_in = (None, True) if optimize else (thetas[c], False)
            g, d = gp_any(a, b, feats, up, "hier", theta=th_in, optimize=opt_in, n_starts=n_starts)
            zs.append((b.soh.values - d["mu"]) / total_sd(d))
        z = np.concatenate(zs); s = np.sqrt(np.mean(z ** 2))
        rng = np.random.default_rng(SEED); bs = []
        for _ in range(B):
            pk = rng.integers(0, len(zs), len(zs)); bs.append(np.sqrt(np.mean(np.concatenate([zs[i] for i in pk]) ** 2)))
        scales[c] = (s, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(zs))
        p = pred[pred.cell == c]; out.append(p.assign(sd=p.sd * s))
    return pd.concat(out, ignore_index=True), scales


# ------------------------------------------------------------------ synthetic label noise
def synth_rep(df, feats, up, sa, sc, rng, modes=("free", "diag", "full"), thetas0=None, n_starts=2, misspec=1.0):
    """One replicate: add N(0, sa^2) per label and N(0, sc^2) per cell to every label (training and test).
    Score each GP variant against the original labels.
    misspec scales the assumed extra label SD supplied to the anchored GPs (1.0 = oracle)."""
    cells = sorted(df.cell.unique())
    off = {c: rng.standard_normal() * sc for c in cells}
    noisy = df.soh.values + sa * rng.standard_normal(len(df)) + np.array([off[c] for c in df.cell.values])
    assumed = (misspec * sa, misspec * sc)
    rows = []
    for m in modes:
        res = []
        for c in cells:
            trm = (df.cell != c).values
            tr = df[trm]; te = df[~trm]
            th0 = None if thetas0 is None else thetas0.get((m, c))
            g, d = gp_any(tr, te, feats, up, m, y_tr=noisy[trm], theta=th0, n_starts=n_starts, extra=assumed)
            # interval for the TRUE SOH: label error of the test label excluded.  GP-free cannot separate it,
            # so its interval uses its whole learned noise (what such a model would report).
            if m == "free":
                s_true = np.sqrt(d["s_lat"] ** 2 + d["s_disc"] ** 2)
            else:
                s_true = np.sqrt(d["s_lat"] ** 2 + d["s_disc"] ** 2 + d["s_cell"] ** 2)
            res.append(pd.DataFrame(dict(cell=c, y_clean=te.soh.values, y_noisy=noisy[~trm], mu=d["mu"], s_true=s_true,
                                         s_disc=d["s_disc"], s_lab=d["s_lab"])))
        r = pd.concat(res, ignore_index=True)
        e = r.y_clean - r.mu
        rows.append(dict(model=m, sa=sa, sc=sc, misspec=misspec, rmse_clean=np.sqrt(np.mean(e ** 2)),
                         rmse_obs=np.sqrt(np.mean((r.y_noisy - r.mu) ** 2)),
                         disc_pp=r.s_disc.mean(), frac_collapse=float(np.mean(r.s_disc < 1e-2)),
                         hw_true=np.mean(Z90 * r.s_true),
                         cov_true=np.mean(np.abs(e) <= Z90 * r.s_true)))
    return rows


# ------------------------------------------------------------------ MC with refitted hyperparameters
def mc_refit(df, feats, up, thetas_nom, k, M, seed, label_draw, rf_trees=100):
    from sklearn.linear_model import BayesianRidge
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(seed); rows = []
    for it in range(M):
        ei, ec = label_draw(df, up, k, rng); yp = df.soh.values + ei + ec
        r = {"it": it}
        for m in ["GP (full), refit", "GP (full), fixed", "BayesRidge", "RF"]:
            se = []
            for c in sorted(df.cell.unique()):
                trm = (df.cell != c).values; tr = df[trm]; te = df[~trm]
                if m.startswith("GP"):
                    opt = m.endswith("refit")
                    g, d = gp_any(tr, te, feats, up, "full", y_tr=yp[trm], theta=thetas_nom[c], optimize=opt, n_starts=1)
                    p = d["mu"]
                else:
                    Xtr, Xte = prep(tr, te, feats); ym, ys = yp[trm].mean(), yp[trm].std(); ytr = (yp[trm] - ym) / ys
                    if m == "BayesRidge":
                        p = BayesianRidge().fit(Xtr, ytr).predict(Xte) * ys + ym
                    else:
                        p = RandomForestRegressor(n_estimators=rf_trees, min_samples_leaf=2, random_state=it, n_jobs=-1).fit(Xtr, ytr).predict(Xte) * ys + ym
                se.append((yp[~trm] - p) ** 2)
            r[m] = np.sqrt(np.mean(np.concatenate(se)))
        rows.append(r)
    return pd.DataFrame(rows)
