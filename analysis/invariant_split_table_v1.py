"""SI Table S4, lower part: the needlet kurtosis against the two parts of Zucchelli's invariants.

PLAN_invariant_split_v2.md (paper repo, 67817463), choice B. Scott on 2026-12-13 agreed to put the split's sentence and
rows in the paper ("3. ok"). Reads reference_outputs/invariant_split_v1.csv (aggregates, written by
invariant_split_v1.py) and writes the rows to reference_outputs/invariant_split_table_v1.tex. reproduce_stats.py imports
rows() and checks that every row appears verbatim in the SI source.

P is the mean signal and the band powers of degrees 2, 4 and 6 (Z_0, Z_22, Z_44, Z_66). H is the other 21 Zucchelli
invariants. K is NK_1 and NK_2. Each entry is the cross-validated gain in age R^2 when the named block is added to a
model that already holds the covariates, the quadratic tensor and the other block. An asterisk marks BH q < 0.05 across
the 14 cells of a test with a positive gain, as in the upper part (invariant_compare_table_v1.py, whose cell format
and regions are imported). Usage: python invariant_split_table_v1.py [--check-only]
"""
import sys
from pathlib import Path

import pandas as pd

from invariant_compare_table_v1 import ROIS, cell

BASE = Path(__file__).resolve().parent
SRC = BASE / "reference_outputs" / "invariant_split_v1.csv"
OUT = BASE / "reference_outputs" / "invariant_split_table_v1.tex"
TESTS = ["K | base+H", "H | base+K", "K | base+P", "P | base+K"]
HEADER = r"Region & NK over H & H over NK & NK over P & P over NK \\"


def rows(T=None):
    """The lower part's LaTeX rows, in order: the header, then a shell line and one row per region for each shell."""
    T = pd.read_csv(SRC) if T is None else T
    out = [HEADER]
    for shell in (1500, 3000):
        out.append(rf"\multicolumn{{5}}{{l}}{{$b={shell}$\,s/mm$^2$}} \\")
        for roi, lab in ROIS:
            g = T[(T.shell == shell) & (T.ROI == roi)].set_index("test")
            out.append(f"{lab} & " + " & ".join(cell(g.loc[t]) for t in TESTS) + r" \\")
    return out


def main():
    T = pd.read_csv(SRC)
    if T.measure.unique().tolist() != ["K"]:
        print("STOP: the input is not the K-mode split")
        sys.exit(3)
    body = "\n".join(rows(T)) + "\n"
    for line in body.splitlines():
        print(line)
    if "--check-only" not in sys.argv:
        OUT.write_bytes(body.encode("utf-8"))
        print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
