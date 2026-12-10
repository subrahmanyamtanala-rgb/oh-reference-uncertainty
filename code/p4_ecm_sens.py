"""
Revision 2: sensitivity of the history-aware equivalent-circuit features (Sec. 3.1) to the
burn-in length of the RC filter and to the number of pulses per identification window.
Same identification as revision 1 (32-point tau grid, 5-400 s; medians over windows in the
3.70-3.95 V and 3.95-4.20 V bands; windows with R1 <= 0 or tau at the grid edge discarded).
"""
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import lfilter

TAU = np.geomspace(5, 400, 32)
MAXW = 60
A = lambda v: np.atleast_1d(np.asarray(v, dtype=float))


def identify(t, I, V, fm):
    dt = np.median(np.diff(t)); q = np.cumsum(np.r_[0, np.diff(t)] * I) / 3600; q = q - q[fm][0]
    best = None
    for tau in TAU:
        e = np.exp(-dt / tau); x = lfilter([1 - e], [1, -e], I)
        X = np.column_stack([np.ones(fm.sum()), -q[fm], -q[fm] ** 2, -I[fm], -x[fm]])
        coef = np.linalg.lstsq(X, V[fm], rcond=None)[0]; r = np.sum((X @ coef - V[fm]) ** 2)
        if best is None or r < best[0]:
            best = (r, tau, coef)
    r, tau, (a, k1, k2, R0, R1) = best
    return dict(R0=R0, R1=R1, tau=tau, dVdQ=k1 + 2 * k2 * np.mean(q[fm]), rmse=np.sqrt(r / fm.sum()),
                Vmean=np.mean(V[fm]), edge=(tau in (TAU[0], TAU[-1])))


def inspect_reference_discharges(raw, cells=("RW9", "RW10", "RW11", "RW12")):
    """Inspect reference discharge currents, durations, and cell availability in NASA .mat files."""
    import os
    rows = []
    for cell in cells:
        fp = f"{raw}/{cell}.mat"
        if not os.path.exists(fp):
            rows.append(dict(cell=cell, available=False))
            continue
        st = sio.loadmat(fp, simplify_cells=True)["data"]["step"]
        ref = [s for s in st if s["comment"] == "reference discharge"]
        currs = np.concatenate([np.abs(A(s["current"])) for s in ref]) if ref else np.array([])
        durs = np.array([A(s["time"])[-1] - A(s["time"])[0] for s in ref]) if ref else np.array([])
        rows.append(dict(
            cell=cell, available=True, n_ref_steps=len(ref),
            I_median_A=float(np.median(currs)) if len(currs) else np.nan,
            I_q25_A=float(np.quantile(currs, 0.25)) if len(currs) else np.nan,
            I_q75_A=float(np.quantile(currs, 0.75)) if len(currs) else np.nan,
            dur_median_s=float(np.median(durs)) if len(durs) else np.nan,
        ))
    return pd.DataFrame(rows)


def extract(raw, burn=900.0, nstep=4, cells=("RW9", "RW10", "RW11")):
    rows = []; wstats = []
    for cell in cells:
        st = sio.loadmat(f"{raw}/{cell}.mat", simplify_cells=True)["data"]["step"]; com = [s["comment"] for s in st]
        rw = np.array([c.endswith("(random walk)") for c in com])
        ref_idx = [i for i, c in enumerate(com) if c == "reference discharge"]; blocks = []
        for i in ref_idx:
            if blocks and i - blocks[-1][-1] <= 4:
                blocks[-1].append(i)
            else:
                blocks.append([i])
        prev = 0
        for bi, bl in enumerate(blocks):
            idx = [j for j in range(prev, bl[0]) if rw[j]]; prev = bl[-1] + 1
            runs = []; cur = []
            for j in idx:
                if cur and j != cur[-1] + 1:
                    runs.append(cur); cur = []
                cur.append(j)
            if cur:
                runs.append(cur)
            seq = [r for r in runs if len(r) >= 12]
            if not seq:
                rows.append(dict(cell=cell, block=bi)); continue
            run = seq[-1][-400:]
            t = np.concatenate([A(st[j]["time"]) for j in run]); I = np.concatenate([A(st[j]["current"]) for j in run])
            V = np.concatenate([A(st[j]["voltage"]) for j in run])
            o = np.argsort(t, kind="stable"); t, I, V = t[o], I[o], V[o]; keep = np.r_[True, np.diff(t) > 0]; t, I, V = t[keep], I[keep], V[keep]
            nonrest = [j for j in run if not com[j].startswith("rest")]
            starts = [A(st[j]["time"])[0] for j in nonrest]
            W = []
            for w0 in range(0, len(nonrest) - nstep, nstep):
                ts = starts[w0]; te = A(st[nonrest[w0 + nstep - 1]]["time"])[-1]
                if ts - t[0] < burn:
                    continue
                seg = (t >= ts - burn) & (t <= te); tt, II, VV = t[seg], I[seg], V[seg]; fm = tt >= ts
                if fm.sum() < 75 * nstep or np.ptp(II[fm]) < 0.5:
                    continue
                W.append(identify(tt, II, VV, fm))
            W = pd.DataFrame(W)
            # keep the same span of operation (about 240 pulses) whatever the window length
            mw = int(round(MAXW * 4 / nstep))
            if len(W) > mw:
                W = W.iloc[-mw:]
            r = dict(cell=cell, block=bi, n_win=len(W))
            if len(W) >= 8:
                for lab, (lo, hi) in {"mid": (3.70, 3.95), "high": (3.95, 4.20)}.items():
                    g = W[(W.Vmean >= lo) & (W.Vmean < hi) & (W.R1 > 0) & (~W.edge)]
                    if len(g) >= 3:
                        for k in ["R0", "R1", "tau", "dVdQ"]:
                            r[f"h{k}_{lab}"] = g[k].median()
                wstats.append(dict(cell=cell, block=bi, nw=len(W), r1neg=(W.R1 <= 0).sum(), edge=W.edge.sum(), rmse=W.rmse.median()))
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(wstats)
