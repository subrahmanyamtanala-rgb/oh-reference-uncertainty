"""
Driver for the revision-2 analyses (Tables 6-7, Fig. 3, Section 4.8 refit paragraph).

Usage:  python -I p4_run_all.py <path to .cache with p2_rw_ecm.csv, p3_D2_all_features.csv,
                                 p2_ox_ica.csv, p3_D2_run.pkl> <raw data folder> <output folder>

The feature tables are produced by the revision-1 notebook (p3_revision_notebook.ipynb).
Run times on one CPU: D2 parts minutes; D3 hierarchical GP about 15 min; each D3 synthetic replicate
about 5 min. Replicate draws depend on the seeds below; the numbers in the manuscript came from runs of
these same functions, so a re-run agrees within the replicate spread reported there.
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_pipeline as pp
import p4_pipeline as p4
import p4_ecm_sens as es

C, RAW, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- data and uncertainty models
E = pd.read_csv(f"{C}/p2_rw_ecm.csv")
D2 = pd.read_csv(f"{C}/p3_D2_all_features.csv")
if "pair_flag" in E.columns:
    D2 = D2.merge(E[["cell", "block", "pair_flag"]].rename(columns={"pair_flag": "is_single"}),
                  on=["cell", "block"], how="left")
    D2["is_single"] = D2["is_single"].fillna(False).astype(bool)
FH = ['hR0_mid', 'hR1_mid', 'htau_mid', 'hdVdQ_mid', 'hR0_high', 'hR1_high', 'htau_high', 'hdVdQ_high']
uA = 0.00862 / np.sqrt(2) / np.sqrt(2) / E.cap0.mean() * 100


def up2(s):
    s = np.asarray(s, float)
    return uA * np.ones_like(s), uA * s / 100


X3 = pd.read_csv(f"{C}/p2_ox_ica.csv")
F3 = ['Qband_3.50_3.70', 'Qband_3.70_3.90', 'Qband_3.90_4.10', 'p1_h', 'p1_v', 'p2_h', 'p2_v', 'p3_h']


def up3(s):
    s = np.asarray(s, float)
    ind = np.sqrt((0.0278 * 0.2887) ** 2 + 0.003 ** 2 + (0.2887 * 0.003 * s) ** 2)
    return ind, 0.2887 / 740 * 100 * s / 100


def up3_updated_budget(s, spatial_K=0.4):
    """D3 sensitivity budget with current Bio-Logic +/-0.1% control (+/-0.01% FSR)
    and Binder MK53 spatial temperature uniformity (+/-spatial_K) as a cell-common error."""
    s = np.asarray(s, float)
    ind = np.sqrt((0.0278 * 0.2887) ** 2 + 0.003 ** 2 + (0.2887 * 0.003 * s) ** 2)
    u_curr = np.sqrt((0.2887 / 740 * 100 * s / 100) ** 2 + (0.001 * 0.2887 * 100 * s / 100) ** 2)
    u_spatial = (spatial_K / np.sqrt(3.0)) * 0.003 * s
    return ind, np.sqrt(u_curr ** 2 + u_spatial ** 2)


# ---------------------------------------------------------------- 0. NASA reference discharge check
if os.path.isdir(RAW):
    es.inspect_reference_discharges(RAW).to_csv(f"{OUT}/p4_nasa_ref_check.csv", index=False)

# ---------------------------------------------------------------- 1. LOBO + nested recalibration & per-cell z_rms (rev 3)
z_rows = []; rec_rows = []
for name, df, F, up, ns in [("D2", D2, FH, up2, 10), ("D3", X3, F3, up3, 10)]:
    preds, thetas, rfP = pp.run_lobo(df, F, up, n_starts=ns)
    for opt in [False, True]:
        rc, sc = pp.recalibrate(df, F, up, preds, thetas, m="GP-anchored (full)", optimize=opt, n_starts=4)
        tot, cells, _ = pp.score(rc)
        rec_rows.append(dict(dataset=name, model="GP-anchored (full)", inner_optimize=opt, **tot))
        for cell_id, (s_val, lo, hi, k_in) in sc.items():
            c_row = cells[cells.cell == cell_id].iloc[0]
            z_rows.append(dict(dataset=name, cell=cell_id, inner_optimize=opt, scale_s=s_val,
                               scale_lo=lo, scale_hi=hi, outer_zrms_recal=c_row.z_rms, cov90_recal=c_row.cov90))
pd.DataFrame(rec_rows).to_csv(f"{OUT}/p4_recal_comparison.csv", index=False)
pd.DataFrame(z_rows).to_csv(f"{OUT}/p4_zrms_percell.csv", index=False)

# ---------------------------------------------------------------- 2. hierarchical GP (Table 7)
for name, df, F, up, ns in [("D2", D2, FH, up2, 10), ("D3", X3, F3, up3, 10)]:
    pred, th = p4.lobo_hier(df, F, up, n_starts=ns)
    rc, sc = p4.recal_hier(df, F, up, pred, th, optimize=True, n_starts=4)
    pickle.dump(dict(pred=pred, recal=rc, thetas=th, scales=sc), open(f"{OUT}/p4_{name}_hier.pkl", "wb"))

# ---------------------------------------------------------------- 3. D3 budget sensitivity (Bio-Logic ctrl + Binder spatial)
b_rows = []
for spK in [0.4, 2.0]:
    up_sens = lambda s, k=spK: up3_updated_budget(s, spatial_K=k)
    preds_s, _, _ = pp.run_lobo(X3, F3, up_sens, models=("GP-anchored (full)",), n_starts=10)
    tot_s, _, _ = pp.score(preds_s["GP-anchored (full)"])
    b_rows.append(dict(spatial_K=spK, **tot_s))
pd.DataFrame(b_rows).to_csv(f"{OUT}/p4_D3_budget_sens.csv", index=False)

# ---------------------------------------------------------------- 4. synthetic label noise + covariance misspecification stress test
rows = []; mrows = []
for scen, common in [("independent", False), ("independent + per-cell common", True)]:
    for sa in [0.5, 1.0, 2.0, 4.0]:
        for rep in range(10):
            rng = np.random.default_rng(1000 * int(2 * sa) + 100 * common + rep)
            for r in p4.synth_rep(D2, FH, up2, sa, sa if common else 0.0, rng, n_starts=2):
                rows.append(dict(r, dataset="D2", scenario=scen, rep=rep))
for rep in range(8):
    rng = np.random.default_rng(5000 + rep)
    for r in p4.synth_rep(X3, F3, up3, 2.0, 2.0, rng, n_starts=2):
        rows.append(dict(r, dataset="D3", scenario="independent + per-cell common", rep=rep))
pd.DataFrame(rows).to_csv(f"{OUT}/p4_synth_raw.csv", index=False)

for misspec in [0.5, 1.0, 1.5]:
    for rep in range(10):
        rng = np.random.default_rng(9000 + int(10 * misspec) + rep)
        for r in p4.synth_rep(D2, FH, up2, 2.0, 2.0, rng, modes=("diag", "full"), n_starts=2, misspec=misspec):
            mrows.append(dict(r, dataset="D2", rep=rep))
pd.DataFrame(mrows).to_csv(f"{OUT}/p4_synth_misspec.csv", index=False)

# ---------------------------------------------------------------- 3. Monte Carlo with refitted hyperparameters (D2)
run = pickle.load(open(f"{C}/p3_D2_run.pkl", "rb"))
MC = {k: p4.mc_refit(D2, FH, up2, run["thetas"], k, M, seed=300 + k, label_draw=pp.label_draw)
      for k, M in [(1, 200), (10, 150)]}
pickle.dump(MC, open(f"{OUT}/p4_D2_mc_refit.pkl", "wb"))

# ---------------------------------------------------------------- 4. sensitivity analyses (Table 6)
lab = D2[["cell", "block", "soh"]]
S = []
for burn, nstep in [(900, 4), (300, 4), (1800, 4), (900, 2), (900, 8)]:
    H, W = es.extract(RAW, burn, nstep)
    D = lab.merge(H, on=["cell", "block"], how="left").dropna(subset=FH, how="all").reset_index(drop=True)
    preds, _, _ = pp.run_lobo(D, FH, up2, models=("GP-anchored (full)", "RF"))
    for m, p in preds.items():
        S.append(dict(variant=f"burn-in {burn} s, {nstep} pulses", model=m, rmse=np.sqrt(np.mean((p.y - p.mu) ** 2)),
                      frac_R1neg=W.r1neg.sum() / W.nw.sum(), frac_edge=W.edge.sum() / W.nw.sum()))
for rule in ["pair mean", "flagged blocks dropped"]:
    E2 = E.copy()
    if rule == "pair mean":
        E2["cap"] = np.nanmean(E2[["cap_a", "cap_b"]], axis=1)
    else:
        E2 = E2[~E2.pair_flag]
    E2["cap0"] = E2.groupby("cell").cap.transform("first")
    E2["soh"] = E2.cap / E2.cap0 * 100
    D = D2.drop(columns="soh").merge(E2[["cell", "block", "soh"]], on=["cell", "block"]).reset_index(drop=True)
    preds, _, _ = pp.run_lobo(D, FH, up2, models=("GP-anchored (full)", "RF"))
    for m, p in preds.items():
        S.append(dict(variant=f"pair rule: {rule}", model=m, rmse=np.sqrt(np.mean((p.y - p.mu) ** 2))))
pd.DataFrame(S).to_csv(f"{OUT}/p4_D2_sensitivity.csv", index=False)
