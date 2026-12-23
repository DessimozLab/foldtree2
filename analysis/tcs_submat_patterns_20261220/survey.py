#!/usr/bin/env python3
"""Survey existing TCS runs joined with their compiled submats; look for patterns.

Read-only over runs/ and models/. Writes outputs to this directory.
"""
import csv, json, os, pickle, re, sys
from collections import defaultdict
import numpy as np

ROOT = "/home/dmoi/projects/foldtree2"
RUNS = os.path.join(ROOT, "runs/optuna_alphabet")
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------- submat parsing ----------
def parse_submat(path):
    """RAxML lower-triangular rate matrix + trailing background-freq line."""
    with open(path) as f:
        lines = [l for l in f.read().splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    freqs = np.array([float(x) for x in lines[-1].split()])
    n = len(freqs)
    mat_lines = lines[: len(lines) - 1]  # everything except the trailing freq line
    assert len(mat_lines) == n, f"{path}: {len(mat_lines)} matrix lines vs n={n}"
    Q = np.zeros((n, n))
    for i in range(n):
        vals = [float(x) for x in mat_lines[i].split()]
        assert len(vals) == i, f"{path}: row {i} has {len(vals)} vals, expected {i}"
        for j, v in enumerate(vals):
            Q[i, j] = v
            Q[j, i] = v
    off = Q.copy()
    np.fill_diagonal(off, 0.0)
    Q[np.diag_indices(n)] = -off.sum(axis=1)  # rows sum to zero
    return Q, freqs, off

def submat_props(path):
    Q, pi, off = parse_submat(path)
    n = Q.shape[0]
    pi = pi / pi.sum()
    H = -(pi[pi > 0] * np.log(pi[pi > 0])).sum()
    eff = float(np.exp(H))
    # generator spectrum (symmetric-rate Q; stationary uniform)
    ev = np.linalg.eigvalsh((Q + Q.T) / 2)  # symmetric part for stability; Q already symmetric off-diag
    ev = np.sort(ev.real)[::-1]  # descending; largest ~0
    lam2 = ev[1] if len(ev) > 1 else np.nan
    halflife = np.log(2) / abs(lam2) if lam2 != 0 else np.nan
    tri = off[np.tril_indices(n, -1)]
    pos = tri[tri > 1e-12]
    p = {
        "n_states": n,
        "pi_sum": float(pi.sum()),
        "pi_entropy_nats": float(H),
        "pi_eff_states": eff,
        "pi_evenness": float(eff / n),
        "pi_max": float(pi.max()),
        "pi_min_pos": float(pi[pi > 0].min()),
        "exc_mean": float(tri.mean()),
        "exc_std": float(tri.std()),
        "exc_max": float(tri.max()),
        "exc_frac_pos": float((tri > 1e-12).mean()),
        "exc_p99_p1_ratio": float(np.percentile(pos, 99) / max(np.percentile(pos, 1), 1e-12)) if len(pos) > 1 else np.nan,
        "spectral_gap": float(abs(lam2)),
        "slowest_halflife": float(halflife),
        "Q_trace": float(np.trace(Q)),
    }
    return p, Q, off, pi

def flatten_off(path):
    Q, pi, off = parse_submat(path)
    n = Q.shape[0]
    return off[np.tril_indices(n, -1)]

# ---------- TCS harvesting ----------
def read_scores_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("score_status") != "defined":
                continue
            try:
                rows.append({
                    "family": r["family"], "dataset": r.get("dataset", ""),
                    "method": r["method"], "n_taxa": int(r["n_taxa"]),
                    "score": float(r["score"]), "root_score": float(r["root_score"]),
                    "root_score_nr": float(r["root_score_nr"]),
                })
            except (ValueError, KeyError):
                continue
    return rows

def read_score_json_dir(root):
    rows = []
    for dirpath, _, files in os.walk(root):
        if "score.json" in files and dirpath.endswith("/tcs"):
            try:
                d = json.load(open(os.path.join(dirpath, "score.json")))
            except Exception:
                continue
            if d.get("score_status") != "defined":
                continue
            rows.append({
                "family": str(d["family"]), "dataset": d.get("dataset", ""),
                "method": d.get("method", ""), "n_taxa": int(d.get("n_taxa", 0)),
                "score": float(d["score"]), "root_score": float(d["root_score"]),
                "root_score_nr": float(d["root_score_nr"]),
            })
    return rows

def harvest(root, prefer_csv=True):
    c = os.path.join(root, "scores.csv")
    if prefer_csv and os.path.exists(c):
        rows = read_scores_csv(c)
        if rows:
            return rows
    return read_score_json_dir(os.path.join(root, "families") if os.path.isdir(os.path.join(root, "families")) else root)

# ---------- arm definitions ----------
ARMS = []  # (cohort, arm_label, method_tag, tcs_root, submat_path_or_None, knobs)

# 25-family marker-gene cohort
aa25 = read_scores_csv(os.path.join(RUNS, "grid_prod40/aa_baseline/scores.csv"))
AA25 = {r["family"]: r for r in aa25}

prod40_submat = os.path.join(RUNS, "prod40_bundle/prod40_submat.txt")
for combo in sorted(os.listdir(os.path.join(RUNS, "grid_prod40"))):
    d = os.path.join(RUNS, "grid_prod40", combo)
    if not os.path.isdir(d) or combo == "aa_baseline":
        continue
    ARMS.append(("marker25", f"grid_prod40/{combo}", "PROD40", d, prod40_submat, combo))

for var in ["FID020", "FID045", "BGUNIF", "PAIRBEST", "SCALE07", "SCALE13"]:
    name = var.lower()
    ARMS.append(("marker25", f"submat_screen/{var}", var, os.path.join(RUNS, "submat_screen/eval", var),
                 os.path.join(RUNS, "submat_screen", f"prod40s_{name}_submat.txt"), var))

for h in ["HEN03", "HEN04", "HEN06"]:
    tau = h[-2:]
    ARMS.append(("marker25", f"hen_eval/{h}", h, os.path.join(RUNS, "hen_eval", h),
                 os.path.join(RUNS, "henikoff_prod40", f"prod40h_hen{tau}_submat.txt"), f"henikoff tau {tau}"))

for s in ["seed0", "seed1", "seed2"]:
    ARMS.append(("marker25", f"seed_eval/{s}", s, os.path.join(RUNS, "pre_run_checks/seed_eval"),
                 os.path.join(RUNS, "pre_run_checks/seeds", s, "bundle", f"trial_{s}_submat.txt"), f"train seed {s}"))

ARMS.append(("marker25", "mk2spot_eval", "MK2SPOT", os.path.join(RUNS, "mk2spot_eval"),
             os.path.join(RUNS, "mk2spot_bundle/mk2spot_submat.txt"), "mk2 converter spot"))
# mk2mask: submat location unknown -> None
ARMS.append(("marker25", "mk2mask_eval", "MK2MASK", os.path.join(RUNS, "mk2mask_eval"), None, "mk2 converter mask"))

# K=10 grid (same 25 families, encmeasure K=10 submat)
enc_submat = os.path.join(RUNS, "encmeasure/bundle/trial_encmeasure_submat.txt")
for combo in sorted(os.listdir(os.path.join(RUNS, "grid"))):
    d = os.path.join(RUNS, "grid", combo)
    if not os.path.isdir(d) or not combo.startswith("PROD10"):
        continue
    ARMS.append(("marker25_K10", f"grid/{combo}", "PROD10", d, enc_submat, combo))

# ---------- collect ----------
def bootstrap_ci(vals, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, float)
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

records = []
per_family = defaultdict(dict)  # (cohort, family) -> {arm: deltas}
submat_cache = {}

for cohort, label, tag, tcs_root, submat, knobs in ARMS:
    if not os.path.isdir(tcs_root):
        print(f"MISSING root: {tcs_root}", file=sys.stderr)
        continue
    rows = harvest(tcs_root)
    by_fam = defaultdict(list)
    for r in rows:
        if r["method"] == tag:
            by_fam[r["family"]].append(r)
    props = None
    r_vs_prod40 = None
    if submat and os.path.exists(submat):
        if submat not in submat_cache:
            submat_cache[submat] = submat_props(submat)
        props = submat_cache[submat][0]
        if submat != prod40_submat and os.path.exists(prod40_submat):
            try:
                a = flatten_off(prod40_submat); b = flatten_off(submat)
                if len(a) == len(b):
                    r_vs_prod40 = float(np.corrcoef(a, b)[0, 1])
            except Exception:
                pass
    deltas = {"score": [], "root_score": [], "root_score_nr": []}
    n_paired = 0
    for fam, rs in by_fam.items():
        if len(rs) != 1:
            continue
        if cohort.startswith("marker25_K10"):
            continue  # K10 combos carry their own AA rows; handled below
        aa = AA25.get(fam)
        if aa is None:
            continue
        r = rs[0]
        n_paired += 1
        for k in deltas:
            deltas[k].append(r[k] - aa[k])
        per_family[(cohort, fam)][label] = {k: r[k] - aa[k] for k in deltas}
    rec = {
        "cohort": cohort, "arm": label, "method_tag": tag, "knobs": knobs,
        "submat": os.path.relpath(submat, ROOT) if submat else "",
        "n_paired": n_paired,
        "mean_delta_score": float(np.mean(deltas["score"])) if deltas["score"] else np.nan,
        "mean_delta_root_score": float(np.mean(deltas["root_score"])) if deltas["root_score"] else np.nan,
        "mean_delta_root_score_nr": float(np.mean(deltas["root_score_nr"])) if deltas["root_score_nr"] else np.nan,
        "r_vs_prod40": r_vs_prod40,
    }
    if deltas["score"]:
        lo, hi = bootstrap_ci(deltas["score"])
        rec["ci95_score"] = f"[{lo:.2f},{hi:.2f}]"
    if props:
        rec.update({k: v for k, v in props.items()})
    records.append(rec)

# K10 grid: AA rows live inside each combo scores.csv
for cohort, label, tag, tcs_root, submat, knobs in ARMS:
    if not cohort.startswith("marker25_K10"):
        continue
    rows = harvest(tcs_root)
    aa_by_fam = {r["family"]: r for r in rows if r["method"] == "AA"}
    arm_by_fam = {r["family"]: r for r in rows if r["method"] == tag}
    rec = next(x for x in records if x["arm"] == label)
    ds, dr, drn = [], [], []
    for fam, r in arm_by_fam.items():
        aa = aa_by_fam.get(fam)
        if aa is None:
            continue
        ds.append(r["score"] - aa["score"]); dr.append(r["root_score"] - aa["root_score"]); drn.append(r["root_score_nr"] - aa["root_score_nr"])
        per_family[(cohort, fam)][label] = {"score": r["score"]-aa["score"], "root_score": r["root_score"]-aa["root_score"], "root_score_nr": r["root_score_nr"]-aa["root_score_nr"]}
    rec["n_paired"] = len(ds)
    rec["mean_delta_score"] = float(np.mean(ds)) if ds else np.nan
    rec["mean_delta_root_score"] = float(np.mean(dr)) if dr else np.nan
    rec["mean_delta_root_score_nr"] = float(np.mean(drn)) if drn else np.nan
    if ds:
        lo, hi = bootstrap_ci(ds)
        rec["ci95_score"] = f"[{lo:.2f},{hi:.2f}]"

# ---------- bench v11 (200-family cohort) ----------
bench = list(csv.DictReader(open(os.path.join(RUNS, "bench/benchmark_scores_v11.csv"))))
bench_rows = [r for r in bench if r["score_status"] == "defined" and r["dataset"] in ("CATH", "OMA")]
by_fm = defaultdict(dict)
for r in bench_rows:
    by_fm[(r["family"], r["dataset"])][r["method"]] = r
prod_submats = {
    "FT2_10": "models/production/10char_minimal_decoder/production_10char_best_encoder_submat.txt",
    "FT2_20": "models/production/20char_minimal_decoder/final_20char_mk2_contactsfix_aa_encoder_full_epoch_41_submat.txt",
    "FT2_30": "models/production/30char_minimal_decoder/final_30char_contacts_aa_encoder_full_epoch_52_submat.txt",
    "FT2_40": "models/production/40char_minimal_decoder/final_40char_mk2_contactsfix_aa_encoder_full_epoch_40_submat.txt",
    "FT2_50": "models/production/50char_minimal_decoder/production_50char_best_encoder_submat.txt",
}
bench_recs = []
for m in ["FT2_10", "FT2_20", "FT2_30", "FT2_40", "FT2_50", "3Di"]:
    ds, dr, drn = [], [], []
    per_ds = defaultdict(lambda: ([], [], []))
    for key, methods in by_fm.items():
        if m not in methods or "AA" not in methods:
            continue
        a = methods["AA"]; x = methods[m]
        d = (float(x["score"]) - float(a["score"]),
             float(x["root_score"]) - float(a["root_score"]),
             float(x["root_score_nr"]) - float(a["root_score_nr"]))
        ds.append(d[0]); dr.append(d[1]); drn.append(d[2])
        per_ds[key[1]][0].append(d[0]); per_ds[key[1]][1].append(d[1]); per_ds[key[1]][2].append(d[2])
    lo, hi = bootstrap_ci(ds) if ds else (np.nan, np.nan)
    rec = {"cohort": "bench200", "arm": m, "method_tag": m, "knobs": "",
           "submat": prod_submats.get(m, ""), "n_paired": len(ds),
           "mean_delta_score": float(np.mean(ds)) if ds else np.nan,
           "mean_delta_root_score": float(np.mean(dr)) if dr else np.nan,
           "mean_delta_root_score_nr": float(np.mean(drn)) if drn else np.nan,
           "ci95_score": f"[{lo:.2f},{hi:.2f}]" if ds else ""}
    for dst, (d0, d1, d2) in per_ds.items():
        rec[f"mean_delta_score_{dst}"] = float(np.mean(d0)) if d0 else np.nan
    p = prod_submats.get(m)
    if p and os.path.exists(os.path.join(ROOT, p)):
        props = submat_props(os.path.join(ROOT, p))[0]
        rec.update(props)
    bench_recs.append(rec)

# ---------- write outputs ----------
cols = ["cohort", "arm", "method_tag", "knobs", "submat", "n_paired",
        "mean_delta_score", "ci95_score", "mean_delta_root_score", "mean_delta_root_score_nr",
        "n_states", "pi_eff_states", "pi_evenness", "pi_entropy_nats", "pi_max", "pi_min_pos",
        "exc_mean", "exc_std", "exc_frac_pos", "exc_p99_p1_ratio",
        "spectral_gap", "slowest_halflife", "r_vs_prod40"]
with open(os.path.join(OUT, "arm_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in sorted(records + bench_recs, key=lambda x: (x["cohort"], x["arm"])):
        w.writerow(r)

# per-family delta matrix (marker25)
fams = sorted({k[1] for k in per_family if k[0] == "marker25"})
arms_m25 = [a[1] for a in ARMS if a[0] == "marker25"]
with open(os.path.join(OUT, "per_family_deltas_marker25.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["family"] + arms_m25)
    for fam in fams:
        row = [fam]
        for arm in arms_m25:
            d = per_family.get(("marker25", fam), {}).get(arm)
            row.append(d["score"] if d else "")
        w.writerow(row)

# submat properties table
with open(os.path.join(OUT, "submat_properties.csv"), "w", newline="") as f:
    w = csv.writer(f)
    keys = None
    rows_out = []
    seen = set()
    for cohort, label, tag, tcs_root, submat, knobs in ARMS:
        if not submat or submat in seen or not os.path.exists(submat):
            continue
        seen.add(submat)
        p = submat_props(submat)[0]
        mj = re.sub(r"_submat\.txt$", "_metrics.json", submat)
        cp = {}
        if os.path.exists(mj):
            try:
                m = json.load(open(mj))
                cp = m.get("compilation_params", {}) or {}
                cp = {k: m.get(k) for k in ["fident_threshold", "total_pair_counts", "nonzero_pairs", "alignment_seed"] if k in m}
                cp.update({f"param_{k}": v for k, v in cp.items()})
            except Exception:
                pass
        rows_out.append((os.path.relpath(submat, ROOT), p, cp))
    if rows_out:
        keys = list(rows_out[0][1].keys())
        w.writerow(["submat"] + keys + [f"meta_{k}" for k in rows_out[0][2].keys()])
        for path, p, cp in rows_out:
            w.writerow([path] + [p[k] for k in keys] + [cp.get(k, "") for k in rows_out[0][2].keys()])

print(json.dumps({"arms": len(records), "bench": len(bench_recs), "families_marker25": len(fams)}, indent=1))
