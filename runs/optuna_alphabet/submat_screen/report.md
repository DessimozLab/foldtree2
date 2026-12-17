# Submat knob OAT screen — prod40 fixed bundle (2026-12-17)

Protocol: 25 sorted cohort families, m100/+I/starts10/seed42, threads 1. Compile-only variants on the prod40 encoder + knob-invariant encoded pool.

Reference (prod40-none, production defaults): mean ΔTCS vs AA = -6.2, root None, root_nr None

| variant | change | ΔTCS vs AA (mean/root/root_nr) | Δ vs none (mean/root/root_nr) | pairs | logodds range | mat dist to none (mean|Δ|, r) |
|---|---|---|---|---|---|---|
| FID020 | fident_thresh 0.30 -> 0.20 | -6.0/None/None | None/None/None | 9.05e+06 | [-3.14, 2.93] | 0.001, 0.996 |
| FID045 | fident_thresh 0.30 -> 0.45 | -6.92/None/None | None/None/None | 1.67e+07 | [-3.43, 3.68] | 0.001, 0.997 |
| PAIRBEST | pair_row first -> best | -6.12/None/None | None/None/None | 1.33e+07 | [-3.30, 3.40] | 0.000, 1.000 |
| BGUNIF | bg_mode accession -> uniform | -6.24/None/None | None/None/None | 1.33e+07 | [-4.82, 2.84] | 0.014, 0.480 |
| SCALE07 | scaling_factor 1.0 -> 0.7 | -6.56/None/None | None/None/None | 1.33e+07 | [-3.30, 3.40] | 0.004, 0.985 |
| SCALE13 | scaling_factor 1.0 -> 1.3 | -5.84/None/None | None/None/None | 1.33e+07 | [-3.30, 3.40] | 0.004, 0.988 |

Context: henikoff weight_mode arms scored -5.56..-5.8 mean ΔTCS vs AA (vs none -6.2), i.e. weight_mode was worth ~+0.4..0.6. A variant "does something" if its Δ vs none is clearly outside the run-to-run/noise band and the matrix-distance diagnostic agrees.
