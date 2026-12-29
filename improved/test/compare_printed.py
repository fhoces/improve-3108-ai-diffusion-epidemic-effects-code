"""Only for a holder of the authors' data: compare a run with the printed cells of Table 4.
python3 test/compare_printed.py <run output folder>
Match rule (frozen before any run): within 4 percent in levels and the same direction; and, when the number has one
or two digits or the band would also pass a wrong variant or "no effect", it must round to the printed digits.
Both conditions hold together. Printed N: 380,805 (columns 1 to 10, 12), 323,703 (11, 13). Printed AIC and log
likelihood of column 1 imply 61 parameters (constant and 60 sector and region dummies).
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
run = sys.argv[1]
tab = pd.read_csv(os.path.join(run, "table4.tsv"), sep="\t").set_index(["column", "term"])
fits = pd.read_csv(os.path.join(run, "fit.tsv"), sep="\t").set_index("column")
for _, r in pd.read_csv(os.path.join(HERE, "targets_printed.tsv"), sep="\t").iterrows():
    got = tab.loc[(r["column"], r["term"])]
    within = abs(got["coef"] - r["printed_coef"]) <= 0.04 * abs(r["printed_coef"]) and got["coef"] * r["printed_coef"] > 0
    rounds = round(got["coef"], 3) == r["printed_coef"]
    print("%s column %d %s: ours %.3f (%.3f), printed %.3f (%.3f); within 4 percent: %s; rounds to printed: %s"
          % (r["place"], r["column"], r["term"], got["coef"], got["se"], r["printed_coef"], r["printed_se"], within, rounds))
for c, n in [(1, 380805), (3, 380805), (4, 380805), (10, 380805), (11, 323703), (13, 323703)]:
    if c in fits.index:
        print("column %d N: ours %d, printed %d" % (c, fits.loc[c, "N"], n))
if 1 in fits.index:
    print("column 1 parameters: ours %d, implied by the printed AIC 61" % fits.loc[1, "k"])
