"""How much of the SH spectral entropy H_SH is the anisotropic share R_aniso read on an entropy scale.

Shannon's chain rule over the band powers gives, in every voxel and exactly,
    H_SH = h(R_aniso) + CDCI_SH,   h(R) = -R ln R - (1 - R) ln(1 - R),   CDCI_SH = R_aniso * H_aniso,
because the isotropic-versus-anisotropic split has two outcomes, so its entropy H(A) is a function of
R_aniso alone. Region means are means of voxel values, so the region mean of h(R_aniso) is exactly
H_SH - CDCI_SH of the region means. This script reports, per shell and region:
  share_h       mean over participants of (H_SH - CDCI_SH) / H_SH, the share of H_SH that is h(R_aniso)
  r_HSH_Raniso  Pearson r of H_SH with R_aniso across participants
  r_HSH_CDCI    Pearson r of H_SH with CDCI_SH across participants
  r_Raniso_Haniso  Pearson r of the two factors of CDCI_SH, R_aniso and H_aniso, across participants
Reads HCP/v1_regions_b{1500,3000}.csv (participant-level, written by v1_analysis.py).
Writes HCP/v1_entropy_share.csv (aggregate, no participant IDs).
Usage: MODELLIGHT_DATA=<dir holding HCP/> python v1_entropy_share.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]


def main():
    rows = []
    for shell in (1500, 3000):
        D = pd.read_csv(HCP / f"v1_regions_b{shell}.csv")
        for roi in ROIS:
            s = D[D.ROI == roi]
            share = (s.H_SH_bp - s.CDCI_bp) / s.H_SH_bp
            rows.append(dict(shell=shell, ROI=roi, n=len(s), R_aniso_mean=s.R_aniso.mean(),
                             share_h=share.mean(),
                             r_HSH_Raniso=np.corrcoef(s.H_SH_bp, s.R_aniso)[0, 1],
                             r_HSH_CDCI=np.corrcoef(s.H_SH_bp, s.CDCI_bp)[0, 1],
                             r_Raniso_Haniso=np.corrcoef(s.R_aniso, s.H_aniso_bp)[0, 1]))
    out = pd.DataFrame(rows)
    out.to_csv(HCP / "v1_entropy_share.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
