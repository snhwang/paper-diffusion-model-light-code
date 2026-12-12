"""C2 of PLAN_stage_c_needlets_v1.md (sha256 05ebd32b, approved by Scott 2026-12-06 21:22): the tie-break on the 50
screen scans, run only because C1 (bsweep_synthetic_v1.csv) left a tie set at b = 1500.

Per scan it runs v2_cohort.py's per-scan code (v1_cohort.py's steps) with both registrations, FLIRT only (lin) and
FLIRT + FNIRT (nonlin), and computes the coherence for each tie-set candidate (standard needlets) and for the hand-set
windows (D, for the check against v1 only). No age or other outcome is read or written.

Measure (plan C2): for each candidate at b = 1500, the Pearson r across the 50 scans between the lin and nonlin region
means of gamma, in each of the seven core regions (CR, ACR, SCR, PCR, genu, body, splenium). The score is the mean r
over the seven. The highest score is chosen. Candidates within 0.01 of it count as tied, and among them the one nearest
B = 3 on a log scale is chosen (fixed 2026-12-05). The b = 3000 values are written for information only.

Checks (exit 3): (a) test_standard_needlets.py passes before any scan. (b) the screen scans are the 50 that have both
registrations in v1_cohort.csv. (c) for FA, MD, R_aniso and D's gamma, both registrations and both shells, the core-
region means agree with v1_cohort.csv at r >= 0.99, so the pipeline matches v1 before it chooses B. (b) and (c) apply
to the full run. The pilot reports the differences only.

Outputs: HCP/bsweep_screen_v1.csv (participant level, never committed) and
reference_outputs/bsweep_screen_summary_v1.csv (aggregate, long: shell, candidate, region, quantity, value; rows
score, in_tie_set and chosen at b = 1500). v2_cohort.py reads the chosen row.
Usage: python bsweep_screen_v1.py run [n|all] [workers]      python bsweep_screen_v1.py analyze
Printed output holds no participant IDs.

K mode (MODELLIGHT_MEASURE=K, analyze only, PLAN_kurtosis_v1.md step 3, sha256 908ffa32, approved by Scott
2026-12-10). The stored HCP/bsweep_screen_v1.csv is read again, and each region mean of gamma is converted to the
needlet kurtosis NK = 1/(1 - gamma) before the lin-nonlin correlation, so a region value is the harmonic mean of the
voxel NK, as in the cohort. The candidates are the NK tie set of v2k_bsweep_synthetic_v1.csv that the stored file
holds. A tie-set member the file lacks is printed and left out. The output is v2k_bsweep_screen_summary_v1.csv. The
plan keeps B = 2.5 if it is in the NK tie set of step 2, so this summary is reported and chooses nothing. Its
"chosen" row applies the C2 rule for information, and the script prints whether it agrees with B = 2.5.
"""
import os
import sys
import time
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v2_cohort as v2c                                       # noqa: E402
import paper_setting as PS                                     # noqa: E402

KMODE = PS.MEASURE == "K"
HCP = v2c.HCP
OUT = Path(os.environ.get("BSWEEP_SCREEN_CSV", str(HCP / "bsweep_screen_v1.csv")))
SUMMARY = v2c.REF / ("v2k_bsweep_screen_summary_v1.csv" if KMODE else "bsweep_screen_summary_v1.csv")
TIE, B_REF, R_MIN = 0.01, 3.0, 0.99
N_SCREEN = 50


def tie_set():
    s = pd.read_csv(v2c.REF / ("v2k_bsweep_synthetic_v1.csv" if KMODE else "bsweep_synthetic_v1.csv"))
    s = s[(s.shell == 1500) & (s.quantity == "in_tie_set") & (s.value > 0.5)]
    return sorted(s.candidate.tolist(), key=lambda c: float(c[1:]) if c != "U" else np.inf)


def forms_for(cands):
    forms = {}
    for c in cands:
        forms[v2c.tag_of(c)] = dict(windows="unfiltered") if c == "U" else dict(windows="standard", B=float(c[1:]))
    forms["D"] = dict(windows="discrete")
    return forms


def run(n, workers):
    r = subprocess.run([sys.executable, str(BASE / "test_standard_needlets.py")], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        v2c.stop("check (a): test_standard_needlets.py failed")
    print("check (a): test_standard_needlets.py passed", flush=True)
    v2c.v1.check_atlas()
    cands = tie_set()
    if len(cands) < 2:
        v2c.stop(f"C1 left no tie ({cands}), so C2 does not run")
    forms = forms_for(cands)
    print(f"tie set {cands}; forms {forms}", flush=True)
    cols = ["Subject_ID", "visit", "age", "sexn", "reg", "reg_q", "reg_method", "shell", "label", "nvox",
            "motion_rel", "outlier_frac", "scan_sec"] + v2c.BASE_MAPS + v2c.form_columns(forms)
    if OUT.exists() and list(pd.read_csv(OUT, nrows=0).columns) != cols:
        v2c.stop("the partial output has other columns than this run would write")
    c, scr = v2c.cohort()
    if len(scr) != N_SCREEN:
        v2c.stop(f"{len(scr)} screen scans, expected {N_SCREEN}")
    done = set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID.astype(str)) if OUT.exists() else set()
    jobs = [(r.Subject_ID, np.nan, r.sexn, str(r.zip), True, forms) for r in c.itertuples()
            if r.Subject_ID in scr and r.Subject_ID not in done]
    if n:
        jobs = jobs[:n]
    print(f"screen scans {len(scr)}, done {len(done)}, to do {len(jobs)}, workers {workers}", flush=True)
    errf = OUT.with_name(OUT.stem + "_errors.csv")
    nerr = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(v2c.one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                nerr += 1
                pd.DataFrame([{"Subject_ID": rows[0].get("Subject_ID") if rows else "", "error": err}]).to_csv(
                    errf, mode="a", header=not errf.exists(), index=False)
            else:
                pd.DataFrame(rows).reindex(columns=cols).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {v2c.mask_ids(err)}", flush=True)
    print(f"run done, {nerr} errors", flush=True)


def analyze():
    d = pd.read_csv(OUT, low_memory=False)
    v1t = pd.read_csv(v2c.V1CSV, low_memory=False)
    full = d.Subject_ID.nunique() >= N_SCREEN
    s2 = set(d.Subject_ID.astype(str))
    l1 = set(v1t[v1t.reg == "lin"].Subject_ID.astype(str))
    print(f"scans {len(s2)}, of them among v1's screen scans {len(s2 & l1)} (v1 has {len(l1)})", flush=True)
    meth = d.drop_duplicates(["Subject_ID", "reg"]).groupby(["reg", "reg_method"]).size()
    print("registration method by pass (scans):", dict(meth), flush=True)
    sec = d.drop_duplicates("Subject_ID").scan_sec
    print(f"scan seconds: median {sec.median():.0f}, max {sec.max():.0f}", flush=True)
    t, worst = v2c.compare_v1(d, v1t)
    v2c.print_compare(t)
    if full:
        if s2 != l1 or len(s2) != N_SCREEN:
            v2c.stop("check (b): the scans differ from v1's 50 screen scans")
        print("check (b) passed: v1's 50 screen scans", flush=True)
        if worst < R_MIN:
            v2c.stop(f"check (c): a core-region correlation with v1 is {worst:.4f}, below {R_MIN}")
        print(f"check (c) passed: lowest core-region correlation with v1 {worst:.6f}", flush=True)
    else:
        print("pilot: differences reported, no stop rule applied", flush=True)

    cands = tie_set()
    if KMODE:
        missing = [c for c in cands if f"gamma_{v2c.tag_of(c)}" not in d.columns]
        if missing:
            print(f"NK tie set members not in the stored screen file, left out: {missing}", flush=True)
        cands = [c for c in cands if c not in missing]
    tags = {v2c.tag_of(c): c for c in cands}
    tags["D"] = "D"
    cols = [f"gamma_{t}" for t in tags]
    rm = v2c.region_means(d, cols)
    if KMODE:
        rm[cols] = PS.to_measure(rm[cols])
    rows = []
    for shell in sorted(rm.shell.unique()):
        for region in v2c.CORE:
            g = rm[(rm.shell == shell) & (rm.region == region)]
            w = g.pivot_table(index="Subject_ID", columns="reg", values=cols)
            for tag, cand in tags.items():
                x, y = w[(f"gamma_{tag}", "lin")], w[(f"gamma_{tag}", "nonlin")]
                ok = x.notna() & y.notna()
                r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() >= 3 else np.nan
                rows.append(dict(shell=int(shell), candidate=cand, region=region, quantity="r_lin_nonlin", value=r))
                rows.append(dict(shell=int(shell), candidate=cand, region=region, quantity="n", value=int(ok.sum())))
    S = pd.DataFrame(rows)
    sc = S[S.quantity == "r_lin_nonlin"].groupby(["shell", "candidate"]).value.mean()
    for (shell, cand), v in sc.items():
        rows.append(dict(shell=int(shell), candidate=cand, region="mean7", quantity="score", value=float(v)))
    with pd.option_context("display.width", 200):
        tab = S[S.quantity == "r_lin_nonlin"].pivot_table(index=["shell", "region"], columns="candidate", values="value")
        print(tab.round(4).to_string())
    if not full:
        print("pilot: fewer than 3 scans per region give no r, so nothing is scored or chosen", flush=True)
        return
    s15 = {c: float(sc[(1500, c)]) for c in cands}
    best = max(s15.values())
    tied = [c for c in cands if s15[c] >= best - TIE]
    pick = min(tied, key=lambda c: abs(np.log(float(c[1:]) / B_REF)) if c != "U" else np.inf)
    for c in cands:
        rows.append(dict(shell=1500, candidate=c, region="", quantity="in_tie_set", value=float(c in tied)))
        rows.append(dict(shell=1500, candidate=c, region="", quantity="chosen", value=float(c == pick)))
    S = pd.DataFrame(rows)
    with pd.option_context("display.width", 200):
        print(S[S.quantity == "score"].pivot_table(index="shell", columns="candidate", values="value").round(4).to_string())
    print(f"b=1500 best score {best:.4f}; tied within {TIE}: {tied}; nearest B = 3 on a log scale: {pick}", flush=True)
    S.to_csv(SUMMARY, index=False)
    print(f"chosen: {pick}; wrote {SUMMARY.name}", flush=True)
    if KMODE:
        print(f"PLAN_kurtosis_v1: B stays 2.5 if it is in the NK tie set of step 2. The C2 rule on NK "
              f"{'agrees' if pick == 'B2.5' else 'picks ' + pick + ', which differs, so this goes to Scott'}.", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if KMODE and mode != "analyze":
        v2c.stop("K mode recomputes the summary from the stored file only (analyze)")
    if mode == "analyze":
        analyze()
        return
    n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "all" else None
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    run(n, workers)


if __name__ == "__main__":
    main()
