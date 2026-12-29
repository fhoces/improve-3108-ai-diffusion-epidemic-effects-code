"""One command for the whole chain: python3 code/run_all.py <inputs folder> [<output folder>] [--settings file.json]

Reads firms.csv, paragraphs.csv, links.csv, subpage_index.csv, subpage_vectors.npy (see README for columns),
builds every variable of Table 1 used in Table 4 of Dahlke et al. (2024), and fits the 13 logit models.
Writes: firm_variables.csv, table4.tsv, fit.tsv, ame.tsv, build_log.tsv, choices.tsv.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from settings import SETTINGS, PLACES  # noqa: E402
import pipeline  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("out", nargs="?", default="out")
    ap.add_argument("--settings", default=None)
    ap.add_argument("--columns", default=None, help="comma list of Table 4 columns (default all 13)")
    a = ap.parse_args(argv)
    S = dict(SETTINGS)
    if a.settings:
        extra = json.load(open(a.settings))
        bad = [k for k in extra if k not in S]
        if bad:
            raise SystemExit("Unknown setting(s): " + ", ".join(bad))
        S.update(extra)
    os.makedirs(a.out, exist_ok=True)
    firms, paras, links, sidx, vecs = pipeline.load_inputs(a.inputs)
    df, log = pipeline.build_variables(firms, paras, links, sidx, vecs, S)
    df.to_csv(os.path.join(a.out, "firm_variables.csv"), index=False)
    cols = [int(c) for c in a.columns.split(",")] if a.columns else None
    tab, fits, ames = pipeline.estimate_all(df, S, cols)
    tab.to_csv(os.path.join(a.out, "table4.tsv"), sep="\t", index=False, float_format="%.6f")
    fits.to_csv(os.path.join(a.out, "fit.tsv"), sep="\t", index=False, float_format="%.6f")
    ames.to_csv(os.path.join(a.out, "ame.tsv"), sep="\t", index=False, float_format="%.6f")
    with open(os.path.join(a.out, "build_log.tsv"), "w") as f:
        for k, v in log.items():
            f.write("%s\t%s\n" % (k, v))
    with open(os.path.join(a.out, "choices.tsv"), "w") as f:
        f.write("switch\tvalue\tplace in the paper\n")
        for k, v in S.items():
            f.write("%s\t%s\t%s\n" % (k, v, PLACES.get(k, "")))
    show = tab[tab["term"].isin(["AI_sec", "AI_reg", "deepAIshare", "degree_ai"]) & tab["column"].isin([3, 4, 10])]
    print(show.to_string(index=False))
    print(fits[["column", "N", "k", "LL", "AIC", "pseudoR2", "converged"]].to_string(index=False))


if __name__ == "__main__":
    main()
