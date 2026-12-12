"""SI Table S4: the needlet kurtosis against Zucchelli's invariants and Schwab's eigenvalue features.

PLAN_invariant_compare_v1.md (paper repo, 89e6662a), Section 5. Scott on 2026-12-12 agreed to the placement ("Yes to
both"): one Discussion sentence and one SI table. Reads reference_outputs/invariant_compare_v1.csv (aggregates, written
by invariant_compare_v1.py) and writes the table rows to reference_outputs/invariant_compare_table_v1.tex.
reproduce_stats.py imports rows() and checks that every row appears verbatim in the SI source.

Each entry is the cross-validated gain in age R^2 when the named block is added to a model that already holds the
covariates, the quadratic tensor and the other block. An asterisk marks BH q < 0.05 across the 14 cells of a test with a
positive gain. Usage: python invariant_compare_table_v1.py [--check-only]
"""
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
SRC = BASE / "reference_outputs" / "invariant_compare_v1.csv"
OUT = BASE / "reference_outputs" / "invariant_compare_table_v1.tex"
ROIS = [("CR_all", "CR"), ("ACR", "ACR"), ("SCR", "SCR"), ("PCR", "PCR"), ("Genu", "Genu"), ("Body", "Body"),
        ("Splenium", "Splenium")]
TESTS = ["K | base+Z", "Z | base+K", "K | base+S", "S | base+K"]


def cell(r):
    s = f"{r.gain:.3f}"
    if s == "-0.000":
        s = "0.000"
    return f"${s}^{{*}}$" if (r.q_bh < 0.05 and r.gain > 0) else f"${s}$"


def rows(T=None):
    """The table's LaTeX rows, in order: a shell line, then one row per region."""
    T = pd.read_csv(SRC) if T is None else T
    out = []
    for shell in (1500, 3000):
        out.append(rf"\multicolumn{{5}}{{l}}{{$b={shell}$\,s/mm$^2$}} \\")
        for roi, lab in ROIS:
            g = T[(T.shell == shell) & (T.ROI == roi)].set_index("test")
            out.append(f"{lab} & " + " & ".join(cell(g.loc[t]) for t in TESTS) + r" \\")
    return out


def main():
    T = pd.read_csv(SRC)
    if T.measure.unique().tolist() != ["K"]:
        print("STOP: the input is not the K-mode comparison")
        sys.exit(3)
    body = "\n".join(rows(T)) + "\n"
    for line in body.splitlines():
        print(line)
    if "--check-only" not in sys.argv:
        OUT.write_bytes(body.encode("utf-8"))
        print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
