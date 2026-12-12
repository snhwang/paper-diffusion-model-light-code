"""Every ROI-level number in the model-light paper, from the V1 rerun (HCP/v1_cohort.csv).

One scan per participant (V1), one atlas registration per scan, descriptors / tensor metrics /
SNR / motion / outliers all from that scan. Regions are the seven pre-specified ROIs (genu, body,
splenium, ACR, SCR, PCR, and all corona radiata) plus the other JHU ICBM-DTI-81 tracts that pass
a two-registration reproducibility screen. Region means are exact voxel-weighted means of the
per-label means.

Sections (printed, and written to HCP/v1_*.csv):
  screen      FLIRT-only vs FLIRT+FNIRT agreement of each tract's mean across the screen subjects;
              a tract passes if FA and R_aniso both reproduce at r >= SCREEN_R
  grid        age partial r (sex + site + motion + outlier fraction) for every descriptor x region,
              BH-FDR across the grid; the four pre-specified primaries with Bonferroni
  noise       the same partial r with the noise power 1/SNR0^2 (region b0 temporal SNR) added,
              and with the SH-fit residual noise power instead
  condition   partial r of the needlet coherence given the tensor modeled to second order (FA, AD, RD,
              their squares and products; MD is a linear function of AD and RD), with a cubic
              sensitivity version and the earlier MD, MD^2, FA set for reference
  beyondrish  partial r of the needlet coherence given R_aniso and H_SH (the RISH summaries)
  incr        10-fold x 5 cvR^2 increment of gamma scales 1-2 over the second-order tensor base
  partition   symmetric comparison for age: FA, MD, gamma_avg each alone (with its square), and the tensor
              and gamma families (each 3 metrics to second order) alone, together, and entered last
  slopes      per-decade age slope of each region mean (v1_age_slopes.csv), for the simulations
  bands       share of anisotropic power in l=2 and l>=4, and the l>=4 share's conditioned age r
  sex         age x sex interaction per cell, BH-FDR, sex-stratified r
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): the cohort, the gamma construction and the file
names come from paper_setting.py. By default (MODELLIGHT_COHORT=v2) the input is HCP/v2_cohort.csv, gamma is standard
needlets at B = 2.5, gamma_avg leaves out the l = 2-only scale (8/15 in every voxel), the per-scale rows are gamma_1
and gamma_2, the partition's gamma family is those two scales to second order, and every output is v2_*.
MODELLIGHT_COHORT=v1 is the earlier record (hand-set windows, scales 0 to 2, outputs v1_*), unchanged.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python v1_analysis.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, RepeatedKFold
import robustness_motion_site as R
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
SCREEN_R = float(os.environ.get("SCREEN_R", "0.9"))
CORE = {"CR_all": [23, 24, 25, 26, 27, 28], "ACR": [23, 24], "SCR": [25, 26], "PCR": [27, 28],
        "Genu": [3], "Body": [4], "Splenium": [5]}
# standard 48-label ICBM-DTI-81 (JHU-ICBM-labels-1mm) names, bilateral pairs merged
TRACTS = {"MCP": [1], "PCT": [2], "GCC": [3], "BCC": [4], "SCC": [5], "FX": [6], "CST": [7, 8],
          "ML": [9, 10], "ICP": [11, 12], "SCP": [13, 14], "CP": [15, 16], "ALIC": [17, 18],
          "PLIC": [19, 20], "RLIC": [21, 22], "ACR": [23, 24], "SCR": [25, 26], "PCR": [27, 28],
          "PTR": [29, 30], "SS": [31, 32], "EC": [33, 34], "CGC": [35, 36], "CGH": [37, 38],
          "FXST": [39, 40], "SLF": [41, 42], "SFO": [43, 44], "UNC": [45, 46], "TAP": [47, 48]}
CORE_TRACTS = {"GCC", "BCC", "SCC", "ACR", "SCR", "PCR", "CR_all"}
DESC = [("FA", "FA"), ("R_aniso", "R_aniso"), ("H_SH", "H_SH_bp"), ("H_aniso", "H_aniso_bp"),
        ("CDCI", "CDCI_bp"), ("PR_aniso", "PR_aniso_bp"), ("gamma_avg", "gamma_inv")] + \
       [(f"gamma_{j}", f"gamma_inv_scale{j}") for j in PS.SCALES]
MAPCOLS = ["R_aniso", "H_SH_bp", "H_aniso_bp", "CDCI_bp", "PR_aniso_bp", "E2_frac", "Ege4_frac",
           "gamma_inv"] + PS.SCALE_COLS + ["FA", "MD", "AD", "RD", "sigres", "tsnr_b0"]
FULL = ["sexn", "site", "motion_rel", "outlier_frac"]
PRIMARIES = [("R_aniso", "CR_all"), ("H_SH_bp", "CR_all"), ("gamma_inv", "CR_all"), ("gamma_inv", "SCR")]


def regions(V, groups):
    """Voxel-weighted region means from per-label means. V: rows of one reg/shell. In K mode the gamma columns are then
    converted to NK (paper_setting.region_measure), so a region's NK is the harmonic mean over all its voxels."""
    out = []
    for name, labs in groups.items():
        s = V[V.label.isin(labs)]
        if s.empty:
            continue
        vals = s[MAPCOLS]
        w = pd.DataFrame(np.repeat(s.nvox.to_numpy(float)[:, None], len(MAPCOLS), 1),
                         index=s.index, columns=MAPCOLS).where(vals.notna(), 0.0)
        num = (vals.fillna(0) * w).groupby(s.Subject_ID).sum()
        den = w.groupby(s.Subject_ID).sum()
        m = (num / den.where(den > 0)).join(s.groupby("Subject_ID").nvox.sum())
        first = s.groupby("Subject_ID")[["age", "sexn", "motion_rel", "outlier_frac"]].first()
        out.append(m.join(first).reset_index().assign(ROI=name))
    return PS.region_measure(pd.concat(out, ignore_index=True))


def load():
    V = PS.read_cohort(HCP)
    V["Subject_ID"] = V.Subject_ID.astype(str)
    site = R.load_site()[["Subject_ID", "site"]]
    return V, site


def pr(s, col, covars, extra=None):
    d = s.copy()
    cov = list(covars)
    if extra is not None:
        for k, v in extra.items():
            d[k] = v
            cov.append(k)
    return R.partial_r(d.rename(columns={"age": "Age"}), col, cov)


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(Xc, y, rcond=None); return y - Xc @ b


def partial(y, a, X):
    """Partial r of y and a given the k columns of X, with its p-value on n - 2 - k df (as R.partial_r).
    pearsonr on the residuals would use n - 2 df."""
    r = stats.pearsonr(resid(y, X), resid(a, X))[0]
    dof = len(y) - 2 - X.shape[1]
    t = r * np.sqrt(dof / max(1 - r * r, 1e-12))
    return r, 2 * stats.t.sf(abs(t), dof)


def covmat(s):
    site_d = pd.get_dummies(s.site, drop_first=True).to_numpy(float)
    c = np.column_stack([s.sexn, ctr(s.motion_rel), ctr(s.outlier_frac)])
    return np.column_stack([c, site_d]) if site_d.size else c


def ctr(x):
    """z-score. Predictors must be on comparable scales: centred MD^2 is ~1e-8, and at that scale the
    least-squares solvers can silently drop the column, which inflates the cross-validated increment."""
    x = np.asarray(x, float); return (x - x.mean()) / x.std()


def tensor_block(s, order=2):
    """The region-mean tensor modeled to `order`: FA, AD, RD (which fix the eigenvalue set, and MD with
    them), plus all their squares and pairwise products for order 2, plus cubes for order 3. Age is not
    linear in the tensor metrics, so a linear tensor model is misspecified. Each column is z-scored."""
    lin = [ctr(s.FA), ctr(s.AD), ctr(s.RD)]
    cols = list(lin)
    if order >= 2:
        cols += [ctr(a * a) for a in lin] + [ctr(lin[i] * lin[j]) for i in range(3) for j in range(i + 1, 3)]
    if order >= 3:
        cols += [ctr(a ** 3) for a in lin]
    return np.column_stack(cols)


def second_order(cols):
    """The metrics, their squares, and their pairwise products, each z-scored (9 columns for three metrics, 5 for
    two), so a family of descriptors is modeled to the same order as tensor_block(s, 2)."""
    lin = [ctr(c) for c in cols]
    k = len(lin)
    return np.column_stack(lin + [ctr(a * a) for a in lin] + [ctr(lin[i] * lin[j]) for i in range(k) for j in range(i + 1, k)])


def screen(V):
    S = V[V.Subject_ID.isin(V[V.reg == "lin"].Subject_ID.unique()) & (V.shell == 1500)]
    rows = []
    for t, labs in dict(TRACTS, CR_all=[23, 24, 25, 26, 27, 28]).items():
        a = regions(S[S.reg == "nonlin"], {t: labs}); b = regions(S[S.reg == "lin"], {t: labs})
        m = a.merge(b, on="Subject_ID", suffixes=("_n", "_l"))
        if len(m) < 10:
            continue
        rec = dict(tract=t, n=len(m), nvox_median=float(m.nvox_n.median()))
        for c in ("FA", "R_aniso", "H_SH_bp", "gamma_inv"):
            rec[f"r_{c}"] = float(np.corrcoef(m[f"{c}_n"], m[f"{c}_l"])[0, 1])
        rec["core"] = t in CORE_TRACTS
        rec["pass"] = bool(rec["r_FA"] >= SCREEN_R and rec["r_R_aniso"] >= SCREEN_R)
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    V, site = load()
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}")
    N = V[V.reg == "nonlin"].Subject_ID.nunique()
    print(f"V1 cohort: {N} participants with rows; screen subjects: {V[V.reg == 'lin'].Subject_ID.nunique()}")

    sc = screen(V)
    sc.to_csv(HCP / PS.name("v1_screen.csv"), index=False)
    print(f"\n[screen] FLIRT vs FLIRT+FNIRT agreement (pass: FA and R_aniso r >= {SCREEN_R})")
    print(sc.round(3).to_string(index=False))
    extra = [t for t in sc[sc["pass"] & ~sc.core].tract]
    groups = dict(CORE, **{t: TRACTS[t] for t in extra})
    print(f"regions analysed: 7 core + {len(extra)} screened tracts: {extra}")

    allrows, grids, cond_rows, incr_rows, band_rows, sex_rows, slope_rows, part_rows = [], [], [], [], [], [], [], []
    for shell in (1500, 3000):
        D = regions(V[(V.reg == "nonlin") & (V.shell == shell)], groups).merge(site, on="Subject_ID", how="left")
        D = D.dropna(subset=["age", "sexn", "site", "motion_rel", "outlier_frac"])
        D["noisepow"] = 1.0 / D.tsnr_b0 ** 2
        D["noisepow_res"] = D.sigres ** 2
        D.to_csv(HCP / PS.name(f"v1_regions_b{shell}.csv"), index=False)   # participant-level: keep out of the repo
        print(f"\n{'=' * 80}\nb={shell}: n={D.Subject_ID.nunique()} "
              f"(men {int((D.drop_duplicates('Subject_ID').sexn == 1).sum())}, "
              f"women {int((D.drop_duplicates('Subject_ID').sexn == 0).sum())}), "
              f"mean age {D.drop_duplicates('Subject_ID').age.mean():.1f}")
        for roi in groups:
            s = D[D.ROI == roi]
            for lab, col in DESC:
                r, p, n = pr(s, col, FULL)
                r0, _, _ = pr(s, col, ["sexn"])
                rn, pn, _ = pr(s, col, FULL, {"np_": s.noisepow})
                Cn = covmat(s)
                r_dn = stats.pearsonr(resid(s[col].to_numpy(float), Cn), resid(s.noisepow.to_numpy(float), Cn))[0]
                rr, _, _ = pr(s, col, FULL, {"npr_": s.noisepow_res})
                allrows.append(dict(shell=shell, ROI=roi, metric=lab, col=col, r=r, p=p, n=n, r_sexonly=r0,
                                    r_noise=rn, p_noise=pn, r_noiseres=rr, r_desc_vs_noise=r_dn))
        G = pd.DataFrame([x for x in allrows if x["shell"] == shell])
        G["q"] = multipletests(G.p, method="fdr_bh")[1]
        grids.append(G)
        print("\n[primaries] full covariates, Bonferroni 0.05/4")
        for col, roi in PRIMARIES:
            g = G[(G.col == col) & (G.ROI == roi)].iloc[0]
            print(f"  {col:10} {roi:7} r={g.r:+.3f} p={g.p:.2e} (Bonf {min(1, 4 * g.p):.1e})  "
                  f"+noise r={g.r_noise:+.3f}  +resnoise r={g.r_noiseres:+.3f}")
        print(f"  grid cells q<0.05: {int((G.q < 0.05).sum())}/{len(G)}; max |r_full - r_sexonly| = "
              f"{(G.r - G.r_sexonly).abs().max():.3f}; max |r_noise - r| = {(G.r_noise - G.r).abs().max():.3f}; "
              f"max |r_noiseres - r| = {(G.r_noiseres - G.r).abs().max():.3f}")
        u = D[D.ROI == "CR_all"]
        print(f"  CR_all b0 SNR median {u.tsnr_b0.median():.1f}; r(noise power, age) = "
              f"{stats.pearsonr(u.noisepow, u.age)[0]:+.3f}")
        print("\n[grid] age partial r (full covariates); * q<0.05")
        piv = G.pivot(index="metric", columns="ROI", values="r").reindex([d[0] for d in DESC])[list(groups)]
        qv = G.pivot(index="metric", columns="ROI", values="q").reindex([d[0] for d in DESC])[list(groups)]
        print(piv.round(3).astype(str).where(qv >= 0.05, piv.round(3).astype(str) + "*").to_string())

        # conditioning, beyond-RISH, bands, incremental R^2
        for roi in groups:
            s = D[D.ROI == roi].reset_index(drop=True)
            Cm = covmat(s); md = ctr(s.MD); fa = ctr(s.FA)
            Xc = np.column_stack([Cm, tensor_block(s, 2)])            # primary: tensor to second order
            Xc3 = np.column_stack([Cm, tensor_block(s, 3)])           # sensitivity: plus cubes
            Xm = np.column_stack([Cm, md, ctr(md ** 2), fa])          # earlier set (MD, MD^2, FA), for reference
            Xr = np.column_stack([Cm, ctr(s.R_aniso), ctr(s.H_SH_bp)])
            a = s.age.to_numpy(float)
            X1 = np.column_stack([Cm, tensor_block(s, 1)])            # linear tensor (misspecified), for contrast
            Xmd = np.column_stack([Cm, md, ctr(md ** 2)])             # diffusivity only
            Xfa = np.column_stack([Cm, fa])
            Xfa_age = np.column_stack([Cm, fa, ctr(s.age), ctr(ctr(s.age) ** 2)])   # same, at fixed age too
            # per-decade age slope of each region mean (covariates partialled), for the aging simulations
            ra = resid(a, Cm)
            for t in ["FA", "MD", "AD", "RD", "R_aniso", "H_SH_bp", "gamma_inv"] + PS.SCALE_COLS + ["Ege4_frac", "tsnr_b0"]:
                yt = s[t].to_numpy(float) * (1e3 if t in ("MD", "AD", "RD") else 1.0)
                slope_rows.append(dict(shell=shell, ROI=roi, metric=t, mean=yt.mean(), sd=yt.std(),
                                       slope_per_decade=10 * float(np.polyfit(ra, resid(yt, Cm), 1)[0])))
            for col in [c for _, c in DESC if c != "FA"] + ["Ege4_frac"]:     # every descriptor, adjusted for the tensor
                yv = s[col].to_numpy(float)
                rc, pc = partial(yv, a, Xc)
                r3, p3 = partial(yv, a, Xc3)
                rm, _ = stats.pearsonr(resid(yv, Xm), resid(a, Xm))
                r1, _ = stats.pearsonr(resid(yv, X1), resid(a, X1))
                rd, _ = stats.pearsonr(resid(yv, Xmd), resid(a, Xmd))
                rb, pb = partial(yv, a, Xr)
                e = resid(yv, Xc)
                cond_rows.append(dict(shell=shell, ROI=roi, col=col, r_cond=rc, p_cond=pc, r_cond_cubic=r3,
                                      p_cond_cubic=p3, r_cond_md_md2_fa=rm, r_cond_linear=r1, r_cond_md_only=rd,
                                      r2_tensor=1 - e.var() / yv.var(),    # share of between-subject variance
                                      r_vs_MD_given_FA=stats.pearsonr(resid(yv, Xfa), resid(s.MD.to_numpy(float), Xfa))[0],
                                      # slope on MD (per 1e-3 mm^2/s) at fixed FA, for the simulations
                                      beta_MD_given_FA=float(np.polyfit(resid(1e3 * s.MD.to_numpy(float), Xfa),
                                                                        resid(yv, Xfa), 1)[0]),
                                      r_vs_MD_given_FA_age=stats.pearsonr(resid(yv, Xfa_age),
                                                                          resid(s.MD.to_numpy(float), Xfa_age))[0],
                                      beta_MD_given_FA_age=float(np.polyfit(resid(1e3 * s.MD.to_numpy(float), Xfa_age),
                                                                            resid(yv, Xfa_age), 1)[0]),
                                      r_beyondrish=rb, p_beyondrish=pb, r_vs_FA=stats.pearsonr(s[col], s.FA)[0]))
            band_rows.append(dict(shell=shell, ROI=roi, E2_frac_mean=s.E2_frac.mean(), E2_frac_sd=s.E2_frac.std(),
                                  Ege4_frac_mean=s.Ege4_frac.mean(),
                                  **{f"r_age_{t}": pr(s, t, FULL)[0] for t in ("MD", "AD", "RD")}))
            y = s.age.to_numpy(float)
            cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
            Xo = np.column_stack([Xc, ctr(s.gamma_inv_scale1), ctr(s.gamma_inv_scale2)])
            b = cross_val_score(LinearRegression(), Xc, y, cv=cv, scoring="r2").mean()
            o = cross_val_score(LinearRegression(), Xo, y, cv=cv, scoring="r2").mean()

            def rss(X):
                Xx = np.column_stack([np.ones(len(X)), X]); bb, *_ = np.linalg.lstsq(Xx, y, rcond=None)
                return ((y - Xx @ bb) ** 2).sum()
            F = ((rss(Xc) - rss(Xo)) / 2) / (rss(Xo) / (len(y) - Xo.shape[1] - 1))
            # does age need the second-order tensor terms? nested F, linear tensor vs second order
            Xl = np.column_stack([Cm, tensor_block(s, 1)])
            k2 = Xc.shape[1] - Xl.shape[1]
            F2 = ((rss(Xl) - rss(Xc)) / k2) / (rss(Xc) / (len(y) - Xc.shape[1] - 1))
            incr_rows.append(dict(shell=shell, ROI=roi, cvR2_base=b, cvR2_org=o, d=o - b,
                                  p=stats.f.sf(F, 2, len(y) - Xo.shape[1] - 1),
                                  p_tensor_order2=stats.f.sf(F2, k2, len(y) - Xc.shape[1] - 1)))
            # symmetric comparison: neither family is handed the variance it shares with the other
            cvr = lambda X: cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()  # noqa: E731
            c0 = cvr(Cm)
            one = lambda v: np.column_stack([Cm, ctr(v), ctr((v - v.mean()) ** 2)])  # noqa: E731
            T2 = tensor_block(s, 2)
            Gm = second_order([s[c] for c in PS.SCALE_COLS])
            rt, rg, rtg = cvr(np.column_stack([Cm, T2])), cvr(np.column_stack([Cm, Gm])), cvr(np.column_stack([Cm, T2, Gm]))
            part_rows.append(dict(shell=shell, ROI=roi, cv_cov=c0,
                                  alone_FA=cvr(one(s.FA.to_numpy(float))) - c0,
                                  alone_MD=cvr(one(s.MD.to_numpy(float))) - c0,
                                  alone_gamma_avg=cvr(one(s.gamma_inv.to_numpy(float))) - c0,
                                  marginal_tensor=rt - c0, marginal_gamma=rg - c0, both=rtg - c0,
                                  unique_tensor=rtg - rg, unique_gamma=rtg - rt, shared=rt + rg - rtg - c0))
            # sex dimorphism
            for lab, col in DESC:
                t = s.rename(columns={col: "m_"})
                fit = smf.ols("m_ ~ age*C(sexn) + C(site) + motion_rel + outlier_frac", data=t).fit()
                pint = [fit.pvalues[k] for k in fit.pvalues.index if k.startswith("age:")][0]
                m_, f_ = t[t.sexn == 1], t[t.sexn == 0]
                sex_rows.append(dict(shell=shell, ROI=roi, metric=lab, p_int=pint,
                                     rM=stats.pearsonr(m_.age, m_.m_)[0], rF=stats.pearsonr(f_.age, f_.m_)[0],
                                     nM=len(m_), nF=len(f_)))
        C_ = pd.DataFrame([x for x in cond_rows if x["shell"] == shell])
        print("\n[condition] gamma | tensor to 2nd order (+covariates), r_cond_cubic adds cubes; "
              "[beyondrish] gamma | R_aniso, H_SH (+covariates)")
        print(C_.round(3).to_string(index=False))
        B_ = pd.DataFrame([x for x in band_rows if x["shell"] == shell])
        print("\n[bands] share of anisotropic power"); print(B_.round(3).to_string(index=False))
        I_ = pd.DataFrame([x for x in incr_rows if x["shell"] == shell])
        print("\n[incr] cvR^2 increment of gamma scales 1-2"); print(I_.round(3).to_string(index=False))
        S_ = pd.DataFrame([x for x in sex_rows if x["shell"] == shell])
        S_["q"] = multipletests(S_.p_int, method="fdr_bh")[1]
        sig = S_[S_.q < 0.05].sort_values("q")
        opp = sig[np.sign(sig.rM) != np.sign(sig.rF)]
        print(f"\n[sex] {len(sig)}/{len(S_)} cells dimorphic (q<0.05); opposite-sign cells: "
              + "; ".join(f"{r.metric} {r.ROI} {r.rM:+.2f}/{r.rF:+.2f}" for r in opp.itertuples()))
        print(sig[["metric", "ROI", "rM", "rF", "q"]].round(3).to_string(index=False))
        for x in sex_rows:
            if x["shell"] == shell:
                x["q"] = float(S_.loc[(S_.ROI == x["ROI"]) & (S_.metric == x["metric"]), "q"].iloc[0])

    pd.concat(grids, ignore_index=True).to_csv(HCP / PS.name("v1_grid.csv"), index=False)
    CD = pd.DataFrame(cond_rows)
    CD["q_cond"] = CD.groupby("shell").p_cond.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    CD.to_csv(HCP / PS.name("v1_condition.csv"), index=False)
    pd.DataFrame(incr_rows).to_csv(HCP / PS.name("v1_incremental.csv"), index=False)
    pd.DataFrame(part_rows).to_csv(HCP / PS.name("v1_partition.csv"), index=False)
    pd.DataFrame(band_rows).to_csv(HCP / PS.name("v1_bands.csv"), index=False)
    pd.DataFrame(slope_rows).to_csv(HCP / PS.name("v1_age_slopes.csv"), index=False)
    pd.DataFrame(sex_rows).to_csv(HCP / PS.name("v1_sex.csv"), index=False)
    print(f"\nwrote HCP/{PS.name('v1_')}{{screen,grid,condition,incremental,partition,bands,age_slopes,sex}}.csv")


if __name__ == "__main__":
    main()
