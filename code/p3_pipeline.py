"""
Revised analysis pipeline (single-author SOH paper, revision 1).

Estimators under leave-one-battery-out (LOBO) validation:
  GP-free, GP-anchored (diagonal label covariance), GP-anchored (full label covariance,
  independent + within-cell common components), Bayesian ridge (MacKay evidence
  approximation, scikit-learn BayesianRidge), random forest (300 trees).
Scores: RMSE, MAE, CRPS, central 90 % interval coverage and its deviation, Winkler interval
score, z_rms; per held-out cell.  Cross-cell variance recalibration with fixed hyperparameters
in an inner leave-one-cell-out loop.  Paired comparison over cells (exhaustive or random
cell bootstrap).  Out-of-distribution distance (Mahalanobis in the training feature space).
GUM-S1 Monte Carlo propagation of the label errors with running convergence statistics.
"""
import itertools
import numpy as np
import pandas as pd
from scipy import stats as ss
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from gpfull import GPFull, label_cov

SEED = 42
Z90 = ss.norm.ppf(0.95)
GP_MODES = {"GP-free": None, "GP-anchored (diagonal)": False, "GP-anchored (full)": True}


def prep(tr, te, feats):
    imp = SimpleImputer(strategy="median").fit(tr[feats])
    sc = StandardScaler().fit(imp.transform(tr[feats]))
    return sc.transform(imp.transform(tr[feats])), sc.transform(imp.transform(te[feats]))


def _apply_single(i_, df):
    if "is_single" in df.columns:
        return np.where(df["is_single"].values, np.sqrt(2.0) * i_, i_)
    return i_


def gp_fold(tr, te, feats, up, mode, theta=None, optimize=True, kernel="matern52", n_starts=4, y_tr=None):
    Xtr, Xte = prep(tr, te, feats)
    ytr_raw = tr.soh.values if y_tr is None else y_tr
    ym, ys = ytr_raw.mean(), ytr_raw.std()
    ytr = (ytr_raw - ym) / ys
    if mode is None:
        S = None
    else:
        i_, c_ = up(tr.soh.values)
        i_ = _apply_single(i_, tr)
        S = label_cov(i_ / ys, c_ / ys, tr.cell.values, full=mode)
    g = GPFull(n_starts=n_starts, seed=SEED, kernel=kernel).fit(Xtr, ytr, S, theta=theta, optimize=optimize)
    mu, vl, sd2 = g.predict(Xte)
    if mode is None:
        ulab = np.zeros(len(te))
    else:
        il, cl = up(te.soh.values)
        il = _apply_single(il, te)
        ulab = np.sqrt(il ** 2 + cl ** 2)
    return g, dict(mu=mu * ys + ym, s_lat=np.sqrt(vl) * ys, s_disc=np.sqrt(sd2) * ys, s_lab=ulab)


def run_lobo(df, feats, up, models=("GP-free", "GP-anchored (diagonal)", "GP-anchored (full)", "BayesRidge", "RF"),
             kernel="matern52", n_starts=4):
    preds, thetas, rfP = {}, {}, {}
    for m in models:
        out = []
        for c in sorted(df.cell.unique()):
            tr = df[df.cell != c]; te = df[df.cell == c]
            if m in GP_MODES:
                g, d = gp_fold(tr, te, feats, up, GP_MODES[m], kernel=kernel, n_starts=n_starts)
                thetas[(m, c)] = g.theta
                d["sd"] = np.sqrt(d["s_lat"] ** 2 + d["s_disc"] ** 2 + d["s_lab"] ** 2)
            else:
                Xtr, Xte = prep(tr, te, feats); ym, ys = tr.soh.mean(), tr.soh.std(); ytr = (tr.soh.values - ym) / ys
                if m == "BayesRidge":
                    mu, sd = BayesianRidge().fit(Xtr, ytr).predict(Xte, return_std=True)
                    d = dict(mu=mu * ys + ym, sd=sd * ys)
                else:
                    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
                    P = np.stack([t.predict(Xte) for t in rf.estimators_], 1) * ys + ym
                    rfP[c] = P; d = dict(mu=P.mean(1), sd=P.std(1))
            out.append(pd.DataFrame(dict(cell=c, y=te.soh.values, **d)))
        preds[m] = pd.concat(out, ignore_index=True)
    return preds, thetas, rfP


def recalibrate(df, feats, up, preds, thetas, m="GP-anchored (full)", optimize=True, n_starts=4):
    """Variance scale per outer fold from inner leave-one-cell-out standardised residuals.
    When optimize=True (default), hyperparameters are re-estimated inside every inner fold to prevent leakage."""
    out = []; scales = {}
    for c in sorted(df.cell.unique()):
        tr = df[df.cell != c]; zs = []
        for ci in tr.cell.unique():
            a = tr[tr.cell != ci]; b = tr[tr.cell == ci]
            th_in = None if optimize else thetas[(m, c)]
            g, d = gp_fold(a, b, feats, up, GP_MODES[m], theta=th_in, optimize=optimize, n_starts=n_starts)
            sd = np.sqrt(d["s_lat"] ** 2 + d["s_disc"] ** 2 + d["s_lab"] ** 2)
            zs.append((b.soh.values - d["mu"]) / sd)
        z = np.concatenate(zs); s = np.sqrt(np.mean(z ** 2))
        # uncertainty of the scale: bootstrap over inner cells (resampling whole held-out cells)
        bs = []
        rng = np.random.default_rng(SEED)
        for _ in range(500):
            pick = rng.integers(0, len(zs), len(zs)); bs.append(np.sqrt(np.mean(np.concatenate([zs[i] for i in pick]) ** 2)))
        scales[c] = (s, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(zs))
        p = preds[m][preds[m].cell == c]
        out.append(p.assign(sd=p.sd * s))
    return pd.concat(out, ignore_index=True), scales


def crps_gauss(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * ss.norm.cdf(z) - 1) + 2 * ss.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_ens(y, P):
    a = np.mean(np.abs(P - y[:, None]), 1)
    b = np.mean(np.abs(P[:, :, None] - P[:, None, :]), (1, 2)) / 2
    return a - b


def interval_score(y, lo, hi, a=0.1):
    return (hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)


def score(p, rfP=None):
    e = p.y - p.mu; lo, hi = p.mu - Z90 * p.sd, p.mu + Z90 * p.sd
    if rfP is not None:
        cr = np.concatenate([crps_ens(p[p.cell == c].y.values, rfP[c]) for c in sorted(p.cell.unique())])
    else:
        cr = crps_gauss(p.y.values, p.mu.values, p.sd.values)
    p = p.assign(se=e ** 2, ae=np.abs(e), cov=(p.y >= lo) & (p.y <= hi), crps=cr, isc=interval_score(p.y, lo, hi),
                 z2=(e / p.sd) ** 2)
    tot = dict(n=len(p), rmse=np.sqrt(p.se.mean()), mae=p.ae.mean(), r2=1 - p.se.sum() / np.sum((p.y - p.y.mean()) ** 2),
               crps=p.crps.mean(), cov90=p["cov"].mean(), cov_dev=p["cov"].mean() - 0.9, hw90=np.mean(Z90 * p.sd),
               iscore=p.isc.mean(), z_rms=np.sqrt(p.z2.mean()))
    cells = p.groupby("cell").agg(n=("y", "size"), rmse=("se", lambda v: np.sqrt(v.mean())), mae=("ae", "mean"),
                                  cov90=("cov", "mean"), crps=("crps", "mean"), iscore=("isc", "mean"),
                                  z_rms=("z2", lambda v: np.sqrt(v.mean()))).reset_index()
    return tot, cells, p


def paired_cells(pa, pb, B=4000, seed=SEED):
    """Pooled-RMSE difference A-B and its distribution over resampled cells (whole cells resampled)."""
    cells = sorted(pa.cell.unique())
    sa = {c: ((pa[pa.cell == c].y - pa[pa.cell == c].mu) ** 2).values for c in cells}
    sb = {c: ((pb[pb.cell == c].y - pb[pb.cell == c].mu) ** 2).values for c in cells}
    def diff(pick):
        a = np.concatenate([sa[c] for c in pick]); b = np.concatenate([sb[c] for c in pick])
        return np.sqrt(a.mean()) - np.sqrt(b.mean())
    d0 = diff(cells)
    if len(cells) <= 4:      # exhaustive enumeration of all resamples
        ds = np.array([diff(pk) for pk in itertools.product(cells, repeat=len(cells))])
    else:
        rng = np.random.default_rng(seed); ds = np.array([diff(rng.choice(cells, len(cells))) for _ in range(B)])
    per = {c: np.sqrt(sa[c].mean()) - np.sqrt(sb[c].mean()) for c in cells}
    return dict(diff=d0, lo=np.percentile(ds, 2.5), hi=np.percentile(ds, 97.5), p_le0=np.mean(ds <= 0),
                cells_A_better=sum(v < 0 for v in per.values()), n_cells=len(cells), n_resamples=len(ds)), per


def mahalanobis_ood(df, feats, q=0.99):
    out = []
    for c in sorted(df.cell.unique()):
        tr = df[df.cell != c]; te = df[df.cell == c]
        Xtr, Xte = prep(tr, te, feats)
        cov = np.cov(Xtr, rowvar=False); P = np.linalg.pinv(cov)
        dtr = np.sqrt(np.einsum("ij,jk,ik->i", Xtr, P, Xtr)); dte = np.sqrt(np.einsum("ij,jk,ik->i", Xte, P, Xte))
        thr = np.quantile(dtr, q)
        out.append(pd.DataFrame(dict(cell=c, y=te.soh.values, d_maha=dte, thr=thr, ood=dte > thr)))
    return pd.concat(out, ignore_index=True)


def label_draw(df, up, k, rng):
    ind, com = up(df.soh.values)
    ind = _apply_single(ind, df)
    cz = {c: rng.standard_normal() for c in df.cell.unique()}
    return k * ind * rng.standard_normal(len(df)), k * com * np.array([cz[c] for c in df.cell.values])


def mc_propagate(df, feats, up, thetas, k, M, seed=SEED, rf_trees=100):
    rng = np.random.default_rng(seed); rows = []
    for it in range(M):
        ei, ec = label_draw(df, up, k, rng); dfp = df.copy(); dfp["soh"] = df.soh.values + ei + ec
        r = {"it": it}
        for m in ["GP-anchored (full)", "BayesRidge", "RF"]:
            se = []
            for c in sorted(dfp.cell.unique()):
                tr = dfp[dfp.cell != c]; te = dfp[dfp.cell == c]
                if m == "GP-anchored (full)":
                    # label covariance evaluated at the nominal labels of the training cells
                    trn = df[df.cell != c]
                    g, d = gp_fold(trn, te, feats, up, True, theta=thetas[(m, c)], optimize=False, y_tr=tr.soh.values)
                    p = d["mu"]
                else:
                    Xtr, Xte = prep(tr, te, feats); ym, ys = tr.soh.mean(), tr.soh.std(); ytr = (tr.soh.values - ym) / ys
                    if m == "BayesRidge":
                        p = BayesianRidge().fit(Xtr, ytr).predict(Xte) * ys + ym
                    else:
                        p = RandomForestRegressor(n_estimators=rf_trees, min_samples_leaf=2, random_state=it, n_jobs=-1).fit(Xtr, ytr).predict(Xte) * ys + ym
                se.append((te.soh.values - p) ** 2)
            r[m] = np.sqrt(np.mean(np.concatenate(se)))
        rows.append(r)
    return pd.DataFrame(rows)


def wilson(p, n, z=1.96):
    den = 1 + z ** 2 / n; cen = (p + z ** 2 / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return cen - half, cen + half
