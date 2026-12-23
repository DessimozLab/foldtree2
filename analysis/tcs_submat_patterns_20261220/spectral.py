#!/usr/bin/env python3
"""Spectral analysis of FoldTree2 submats under the TRUE RAxML-NG model.

RAxML-NG semantics (verified empirically 2026-12-20 with a toy MULTI4 run):
  *_submat.txt = n(n-1)/2 row-major lower-triangular GTR EXCHANGEABILITIES
  s_ij (symmetrized by makesubmat), then n stationary frequencies pi, used
  FIXED ("+FU"); the custom matrix is not re-optimized (free parameters =
  branch lengths only). The fitted model is the reversible CTMC
  q_ij = s_ij * pi_j with stationary distribution pi  (interpretation B).

The earlier survey's spectral_gap/slowest_halflife columns read the file as a
raw symmetric rate matrix (interpretation A, uniform stationary). This script
computes the spectrum of the model inference actually used (B), rescaled so
the expected substitutions per site = 1 (comparable time axis), plus E1-style
retention/resolution curves, and joins everything with the TCS deltas.

Outputs: spectral_summary.csv + printed pattern diagnostics.
"""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/dmoi/projects/foldtree2")
ANA = ROOT / "analysis/tcs_submat_patterns_20261220"
LN2 = math.log(2.0)

# ---------------------------------------------------------------- inventory
SUBMAT_PATHS = [
    # production K series (bench200 arms)
    "models/production/10char_minimal_decoder/production_10char_best_encoder_submat.txt",
    "models/production/20char_minimal_decoder/final_20char_mk2_contactsfix_aa_encoder_full_epoch_41_submat.txt",
    "models/production/30char_minimal_decoder/final_30char_contacts_aa_encoder_full_epoch_52_submat.txt",
    "models/production/40char_minimal_decoder/final_40char_mk2_contactsfix_aa_encoder_full_epoch_40_submat.txt",
    "models/production/50char_minimal_decoder/production_50char_best_encoder_submat.txt",
    # marker25 arms
    "runs/optuna_alphabet/prod40_bundle/prod40_submat.txt",
    "runs/optuna_alphabet/encmeasure/bundle/trial_encmeasure_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_fid020_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_fid045_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_bgunif_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_pairbest_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_scale07_submat.txt",
    "runs/optuna_alphabet/submat_screen/prod40s_scale13_submat.txt",
    "runs/optuna_alphabet/henikoff_prod40/prod40c_none_submat.txt",
    "runs/optuna_alphabet/henikoff_prod40/prod40h_hen03_submat.txt",
    "runs/optuna_alphabet/henikoff_prod40/prod40h_hen04_submat.txt",
    "runs/optuna_alphabet/henikoff_prod40/prod40h_hen06_submat.txt",
    "runs/optuna_alphabet/pre_run_checks/seeds/seed0/bundle/trial_seed0_submat.txt",
    "runs/optuna_alphabet/pre_run_checks/seeds/seed1/bundle/trial_seed1_submat.txt",
    "runs/optuna_alphabet/pre_run_checks/seeds/seed2/bundle/trial_seed2_submat.txt",
    "runs/optuna_alphabet/mk2spot_bundle/mk2spot_submat.txt",
    # property-only (no TCS eval arms found)
    "runs/optuna_alphabet/base_40ep/bundle/trial_base_40ep_submat.txt",
    "runs/optuna_alphabet/pre_run_checks/smoke/k50_40ep/bundle/trial_k50_40ep_submat.txt",
]


def parse_submat(path: Path):
    """Token-based parse: n(n-1)/2 row-major lower-tri exchangeabilities + n freqs."""
    toks = np.array([float(x) for x in path.read_text().split()])
    disc = 1 + 8 * len(toks)
    r = math.isqrt(disc)
    if r * r != disc:
        raise ValueError(f"{path}: {len(toks)} tokens not of form n(n+1)/2")
    n = (r - 1) // 2
    k = n * (n - 1) // 2
    s = np.zeros((n, n))
    idx = 0
    for i in range(1, n):
        for j in range(i):
            v = toks[idx]
            s[i, j] = s[j, i] = v
            idx += 1
    pi = toks[k:].copy()
    pi = pi / pi.sum()
    return s, pi


def mutinfo(P, pi):
    """I(t) = sum_ij pi_i P_ij log2(P_ij / pi_j)  [bits]."""
    P = np.maximum(P, 0.0)
    mask = P > 1e-300
    lr = np.zeros_like(P)
    Pj = np.broadcast_to(pi[None, :], P.shape)
    lr[mask] = np.log2(P[mask] / Pj[mask])
    return float((pi[:, None] * P * lr).sum())


def analyze(s, pi, t_grid):
    n = len(pi)
    sq = np.sqrt(pi)
    # ---- interpretation B: true model q_ij = s_ij * pi_j ----
    QB = s * pi[None, :]
    np.fill_diagonal(QB, 0.0)
    QB[np.arange(n), np.arange(n)] = -QB.sum(axis=1)
    rho = float(-(pi * np.diag(QB)).sum())          # expected rate AS WRITTEN
    QB /= rho                                        # rescaled: expected rate = 1
    # symmetric similar matrix M = D^1/2 Q D^-1/2:
    #   off-diag M_ij = sqrt(pi_i pi_j) s~_ij, diag M_ii = q~_ii (NOT zero!)
    M = (sq[:, None] * sq[None, :]) * (s / rho)
    np.fill_diagonal(M, np.diag(QB))
    M = (M + M.T) / 2.0
    lam, U = np.linalg.eigh(M)
    order = np.argsort(-lam)                         # descending: 0 first
    lam, U = lam[order], U[:, order]
    gapB = abs(float(lam[1]))
    hlB = LN2 / gapB if gapB > 0 else float("inf")
    hl3 = LN2 / abs(float(lam[2])) if abs(lam[2]) > 0 else float("inf")
    nz = lam[1:]
    with np.errstate(divide="ignore"):
        n_slow = int((LN2 / np.abs(nz) > 0.5).sum())
    eff = float((np.abs(nz).sum() ** 2) / (nz ** 2).sum()) if (nz ** 2).sum() > 0 else float("nan")
    # ---- interpretation A: raw symmetric rates, uniform stationary ----
    QA = s.copy()
    np.fill_diagonal(QA, 0.0)
    QA[np.arange(n), np.arange(n)] = -QA.sum(axis=1)
    erA = float(-QA.diagonal().mean())                # uniform-stationary expected rate
    lamA = np.sort(np.linalg.eigvalsh(QA / erA))[::-1]
    gapA = abs(float(lamA[1]))
    hlA = LN2 / gapA if gapA > 0 else float("inf")
    # ---- E1-style curves on the rescaled B model ----
    H = float(-(pi * np.log2(np.where(pi > 0, pi, 1.0))).sum())

    def P_of_t(t):
        X = (U * np.exp(lam * t)[None, :]) @ U.T
        return X * (sq[None, :] / sq[:, None])        # D^-1/2 X D^1/2

    I_at, S_at = {}, {}
    for t in (0.25, 0.5, 1.0, 2.0, 4.0):
        P = P_of_t(t)
        I_at[t] = mutinfo(P, pi)
        S_at[t] = float((pi * np.diag(P)).sum())
    R, tJ = [], []
    for t in t_grid:
        P = P_of_t(t)
        R.append(mutinfo(P, pi) / H)
        QP = QB @ P
        term = np.where(P > 1e-300, (QP ** 2) / np.maximum(P, 1e-300), 0.0)
        J = float((pi[:, None] * term).sum())
        tJ.append(t * t * J)
    R, tJ = np.array(R), np.array(tJ)

    def crossing(thr):
        below = np.where(R < thr)[0]
        if len(below) == 0:
            return float("nan")
        i = int(below[0])
        if i == 0:
            return float(t_grid[0])
        x0, x1 = math.log(t_grid[i - 1]), math.log(t_grid[i])
        y0, y1 = R[i - 1], R[i]
        return math.exp(x0 + (thr - y0) / (y1 - y0) * (x1 - x0))

    ipk = int(np.argmax(tJ))
    return dict(
        rho=rho, gapB=gapB, hlB=hlB, hl3=hl3, n_slow=n_slow, eff=eff,
        gapA=gapA, hlA=hlA, erA=erA,
        H=H, I1H=I_at[1.0] / H, I05H=I_at[0.5] / H, I2H=I_at[2.0] / H,
        S05=S_at[0.5], S1=S_at[1.0], S2=S_at[2.0], S4=S_at[4.0],
        t50=crossing(0.5), t10=crossing(0.1),
        tJ_peak=float(t_grid[ipk]), tJ_max=float(tJ[ipk]),
    )


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float)
        order = np.argsort(v)
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        # average ties
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    t_grid = np.logspace(-2, 2.0, 45)
    # ---- parse + dedupe ----
    records = {}
    for rel in SUBMAT_PATHS:
        p = ROOT / rel
        if not p.exists():
            print(f"MISSING: {rel}")
            continue
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        if sha in records:
            records[sha]["dupe_paths"].append(rel)
            continue
        s, pi = parse_submat(p)
        k_raw = len(pi)
        keep = pi > 0
        n_pruned = int((~keep).sum())
        if n_pruned:
            s = s[np.ix_(keep, keep)]
            pi = pi[keep] / pi[keep].sum()
        st = analyze(s, pi, t_grid)
        n = len(pi)
        pi_eff = float(np.exp(-(pi * np.log(np.where(pi > 0, pi, 1))).sum()))
        records[sha] = dict(
            label=f"{p.parent.name}/{p.stem.replace('_submat','')}",
            path=rel, sha=sha, K=n, K_raw=k_raw, n_pruned=n_pruned,
            dupe_paths=[],
            pi_eff=pi_eff,
            pi_evenness=pi_eff / n,
            pi_max=float(pi.max()),
            **st,
        )
    # ---- join arms ----
    arms_by_sha = {}
    with open(ANA / "arm_summary.csv") as f:
        for r in csv.DictReader(f):
            sub = r["submat"].strip()
            if not sub:
                continue
            p = ROOT / sub
            if not p.exists():
                continue
            sha = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
            arms_by_sha.setdefault(sha, []).append(
                (r["arm"], float(r["mean_delta_score"])))
    for sha, rec in records.items():
        arms = arms_by_sha.get(sha, [])
        rec["n_arms"] = len(arms)
        if arms:
            d = [a[1] for a in arms]
            rec["dTCS_mean"] = float(np.mean(d))
            rec["dTCS_min"] = float(np.min(d))
            rec["dTCS_max"] = float(np.max(d))
            rec["arms"] = ";".join(a[0] for a in arms)
        else:
            rec["dTCS_mean"] = rec["dTCS_min"] = rec["dTCS_max"] = float("nan")
            rec["arms"] = ""
    # ---- write CSV ----
    cols = ["label", "path", "sha", "K", "K_raw", "n_pruned", "pi_eff",
            "pi_evenness", "pi_max",
            "rho", "gapA", "hlA", "gapB", "hlB", "hl3", "n_slow", "eff",
            "I1H", "I05H", "I2H", "S05", "S1", "S2", "S4",
            "t50", "t10", "tJ_peak", "tJ_max", "n_arms",
            "dTCS_mean", "dTCS_min", "dTCS_max", "arms", "dupe_paths"]
    rows = sorted(records.values(), key=lambda r: (r["K"], r["label"]))
    with open(ANA / "spectral_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = dict(r)
            out["dupe_paths"] = ";".join(r["dupe_paths"])
            w.writerow({k: out.get(k, "") for k in cols})
    # ---- diagnostics ----
    print(f"{'label':<52} {'K':>3} {'rho':>7} {'gapB':>6} {'hlB':>6} {'nslw':>4} "
          f"{'eff':>5} {'I1/H':>6} {'S1':>6} {'t50':>6} {'tJpk':>5} {'arms':>4} {'dTCS':>7}")
    for r in rows:
        dm = r["dTCS_mean"]
        print(f"{r['label']:<52} {r['K']:>3} {r['rho']:>7.4f} {r['gapB']:>6.3f} "
              f"{r['hlB']:>6.3f} {r['n_slow']:>4} {r['eff']:>5.1f} {r['I1H']:>6.3f} "
              f"{r['S1']:>6.3f} {r['t50']:>6.2f} {r['tJ_peak']:>5.2f} "
              f"{r['n_arms']:>4} {dm:>+7.2f}" if not math.isnan(dm) else
              f"{r['label']:<52} {r['K']:>3} {r['rho']:>7.4f} {r['gapB']:>6.3f} "
              f"{r['hlB']:>6.3f} {r['n_slow']:>4} {r['eff']:>5.1f} {r['I1H']:>6.3f} "
              f"{r['S1']:>6.3f} {r['t50']:>6.2f} {r['tJ_peak']:>5.2f} "
              f"{r['n_arms']:>4} {'   n/a':>7}")

    wt = [r for r in rows if r["n_arms"] > 0]
    print("\n== Spearman correlations with mean dTCS (submats with TCS arms, n=%d) ==" % len(wt))
    y = [r["dTCS_mean"] for r in wt]
    for prop in ["gapB", "hlB", "n_slow", "eff", "I1H", "t50", "tJ_max",
                 "rho", "pi_evenness", "gapA"]:
        x = [r[prop] for r in wt]
        print(f"  {prop:<12} spearman={spearman(x, y):+.3f}  pearson={pearson(x, y):+.3f}")

    k40 = [r for r in wt if r["K"] == 40]
    print("\n== within-K=40 only (n=%d) ==" % len(k40))
    y40 = [r["dTCS_mean"] for r in k40]
    for prop in ["gapB", "hlB", "I1H", "t50", "rho", "pi_evenness"]:
        x = [r[prop] for r in k40]
        print(f"  {prop:<12} spearman={spearman(x, y40):+.3f}")

    print("\n== K series (production submats) ==")
    for r in rows:
        if r["label"].startswith(("10char", "20char", "30char", "40char", "50char")) or \
           ("production" in r["path"] and r["n_arms"] > 0):
            print(f"  K={r['K']:>2} {r['label']:<58} rho={r['rho']:.4f} gapB={r['gapB']:.3f} "
                  f"hlB={r['hlB']:.3f} I1/H={r['I1H']:.3f} t50={r['t50']:.2f} "
                  f"dTCS={r['dTCS_mean']:+.2f}")

    print("\n== seeds (K=40 retrain) ==")
    for r in rows:
        if "seed" in r["label"]:
            print(f"  {r['label']:<40} gapB={r['gapB']:.3f} hlB={r['hlB']:.3f} "
                  f"I1/H={r['I1H']:.3f} pi_even={r['pi_evenness']:.3f} dTCS={r['dTCS_mean']:+.2f}")

    print("\n== OAT/henikoff/mk2spot vs prod40 default (K=40) ==")
    base = next((r for r in rows
                 if any(p.endswith("prod40_bundle/prod40_submat.txt")
                        for p in [r["path"], *r["dupe_paths"]])),
                None)
    anchor = None
    with open(ANA / "arm_summary.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "grid_prod40/PROD40_m100__I":
                anchor = float(r["mean_delta_score"])
    if base:
        print(f"  prod40 default: gapB={base['gapB']:.3f} hlB={base['hlB']:.3f} "
              f"I1/H={base['I1H']:.3f} t50={base['t50']:.2f} "
              f"(13-arm protocol-mean dTCS={base['dTCS_mean']:+.2f}; "
              f"m100__I anchor={anchor:+.2f})")
        for r in rows:
            if r is base or r["K"] != 40 or r["n_arms"] == 0:
                continue
            if any(t in r["label"] for t in ("fid", "bgunif", "pairbest", "scale", "hen", "mk2spot", "seed")):
                print(f"  {r['label']:<44} dgapB={r['gapB']-base['gapB']:+.3f} "
                      f"dI1H={r['I1H']-base['I1H']:+.3f} dt50={r['t50']-base['t50']:+.2f} "
                      f"dTCS_vs_anchor={r['dTCS_mean']-anchor:+.2f}")


if __name__ == "__main__":
    main()