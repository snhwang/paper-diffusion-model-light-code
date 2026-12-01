"""Build the FULL TBSS design: age + age^2 + sex + age*sex + site + motion +
outlier, for the N=1379 randomise re-run (primary-model adjustment).

Motion + outlier are read from the SHELL-SPECIFIC quality files, because the
b1500 and b3000 manifests select different visits for 275 subjects, so each
shell's covariates must come from its own sessions:
    b1500 -> HCP/quality_n1379.csv        (subject_id, visit, motion, outlier)
    b3000 -> HCP/quality_b3000_n1379.csv
Site is subject-level (from the AABC demographics).

Row order follows manifest_n1379_b{bval}.tsv (the order the TBSS 4D was stacked).
10 EVs; contrasts = adjusted age effect only (tstat1 +age, tstat2 -age).
Outputs: HCP/design_full_b{bval}.txt, HCP/contrast_full.txt. Aborts if any
covariate is missing for any manifest subject (would misalign the 4D).
"""
import csv
import math
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
HCP = BASE / "HCP"
QUALITY = {1500: "quality_n1379.csv", 3000: "quality_b3000_n1379.csv"}
# AABC demographics: id_event = <Subject_ID>_<Visit>; acquisition site is subject-level.
DEMOG = HCP / "AABC2_subjects_2026_02_05_14_29_11.csv"


def load_site():
    """Return {subject_id: acquisition_site} (V1 visit; site is stable per subject)."""
    d = pd.read_csv(DEMOG, low_memory=False)
    d["Subject_ID"] = d["id_event"].str.rsplit("_", n=1).str[0]
    d["visit"] = d["id_event"].str.rsplit("_", n=1).str[1]
    d = d[d["visit"] == "V1"].drop_duplicates("Subject_ID")
    return dict(zip(d["Subject_ID"], d["site"]))


def _mean(x): return sum(x) / len(x)
def _demean(x):
    m = _mean(x); return [v - m for v in x]
def _corr(a, b):
    ma, mb = _mean(a), _mean(b)
    num = sum((a[i]-ma)*(b[i]-mb) for i in range(len(a)))
    da = math.sqrt(sum((x-ma)**2 for x in a)); db = math.sqrt(sum((x-mb)**2 for x in b))
    return num/(da*db) if da*db else float("nan")


def load_quality(bval):
    q = pd.read_csv(HCP / QUALITY[bval])
    mot = dict(zip(q.subject_id, q.motion))
    out = dict(zip(q.subject_id, q.outlier))
    return mot, out


def build(bval, site_map, site_levels):
    man = HCP / f"manifest_n1379_b{bval}.tsv"
    sid, age, sex = [], [], []
    with open(man) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            sid.append(r["subject_id"]); age.append(float(r["age"])); sex.append(r["sex"].strip().upper())
    n = len(sid)
    mot_map, out_map = load_quality(bval)

    miss = [s for s in sid if s not in site_map or s not in mot_map or s not in out_map]
    if miss:
        raise SystemExit(f"ABORT b={bval}: {len(miss)} subjects missing a covariate, e.g. {miss[:5]}")

    age_c = _demean(age)
    age2_c = _demean([x*x for x in age_c])
    sex_code = [1.0 if s == "M" else 0.0 for s in sex]
    sex_c = _demean(sex_code)
    inter_c = _demean([age_c[i]*sex_c[i] for i in range(n)])
    motion_c = _demean([float(mot_map[s]) for s in sid])
    out_c = _demean([float(out_map[s]) for s in sid])
    ref = site_levels[0]
    dummies = [_demean([1.0 if site_map[s] == lvl else 0.0 for s in sid]) for lvl in site_levels[1:]]

    cols = [[1.0]*n, age_c, age2_c, sex_c, inter_c] + dummies + [motion_c, out_c]
    n_ev = len(cols)
    design = HCP / f"design_full_b{bval}.txt"
    with open(design, "w") as f:
        for i in range(n):
            f.write(" ".join(f"{cols[j][i]:.6f}" for j in range(n_ev)) + "\n")

    print(f"b={bval}: n={n} EVs={n_ev} covar-file={QUALITY[bval]} site ref='{ref}'")
    print(f"  collinearity w/ age: motion={_corr(age_c, motion_c):+.3f} outlier={_corr(age_c, out_c):+.3f} "
          + " ".join(f"site[{site_levels[k+1]}]={_corr(age_c, dummies[k]):+.3f}" for k in range(len(dummies))))
    print(f"  wrote {design} ({n} x {n_ev})")
    return n_ev


def main():
    site = load_site()
    site_levels = sorted(set(site.values()))
    print(f"sites ({len(site_levels)}): {site_levels}")
    n_ev = None
    for bval in (1500, 3000):
        n_ev = build(bval, site, site_levels)
    con = HCP / "contrast_full.txt"
    with open(con, "w") as f:
        plus = ["0"]*n_ev; plus[1] = "1"
        minus = ["0"]*n_ev; minus[1] = "-1"
        f.write(" ".join(plus) + "\n"); f.write(" ".join(minus) + "\n")
    print(f"\ncontrasts (tstat1 +age, tstat2 -age) -> {con} ({n_ev} cols)")


if __name__ == "__main__":
    main()
