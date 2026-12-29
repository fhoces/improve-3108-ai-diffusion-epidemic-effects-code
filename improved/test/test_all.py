"""Checks of the build. python3 test/test_all.py <code folder> <made-up inputs> <run output folder> [<checks file>]

1. toy: five firms worked by hand (values in the comments below), every variable of steps 1 to 8.
2. independent: plain loops over the raw made-up files, against firm_variables.csv (steps 1 to 7; closeness on the
   largest component and exact betweenness by breadth-first search, added at the second check).
3. design: the number of parameters of column 4, counted here from the A*38 and NUTS1 codes.
4. R: column 4 fitted again with glm() and sandwich (HC0) in R on the same firms, own sector and region codes.
5. signs: the effects built into the made-up files are recovered (positive, z > 2).
Exit code 1 if any check fails.
"""
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []


def check(name, got, want, tol=1e-9):
    ok = (got is None and want is None) or (
        got is not None and want is not None and not (isinstance(got, float) and math.isnan(got))
        and abs(got - want) <= tol * max(1.0, abs(want)))
    RESULTS.append((name, got, want, ok))
    return ok


# ------------------------------------------------------------------ 1. toy, by hand
def toy(code_dir):
    sys.path.insert(0, code_dir)
    import importlib
    import settings
    import pipeline
    importlib.reload(settings)
    importlib.reload(pipeline)
    S = dict(settings.SETTINGS)
    d = tempfile.mkdtemp()
    firms = pd.DataFrame({
        "bvd_id": ["F1", "F2", "F3", "F4", "F5"], "country": ["DE"] * 5,
        "nuts3": ["DE111", "DE111", "DE111", "DE112", "DE112"],
        "nace4": ["6201", "6201", "4711", "6202", "4719"],
        "employees": [10, 1, 3, 100, 5], "founding_year": [2012, 2000, 2019, 1922, 2017],
        "municipality_pop": [50000, 49999, 120000, 800, 60000],
        "lat": [0.0, 0.0, 0.0, 0.0, 0.0], "lon": [0.0, 1.0, 2.0, 4.0, 3.0],
        "InnoProb": [0.5, 0.2, 0.1, 0.3, 0.04]})
    firms.to_csv(os.path.join(d, "firms.csv"), index=False)
    pd.DataFrame({"bvd_id": ["F1", "F1", "F2", "F4"], "paragraph_id": ["a", "b", "c", "d"],
                  "p_deep": [0.9, 0.2, 0.3, 0.6]}).to_csv(os.path.join(d, "paragraphs.csv"), index=False)
    pd.DataFrame({"source_bvd_id": ["F1", "F2", "F3", "F3", "F5", "F3", "F5"],
                  "target_bvd_id": ["F2", "F1", "F1", "F4", "F3", "F1", "F5"]}).to_csv(
        os.path.join(d, "links.csv"), index=False)
    pd.DataFrame({"bvd_id": ["F1", "F1", "F2", "F3", "F4", "F5"]}).to_csv(os.path.join(d, "subpage_index.csv"), index=False)
    np.save(os.path.join(d, "subpage_vectors.npy"),
            np.array([[1, 0], [1, 0], [0, 1], [1, 1], [1, 0], [-1, 0]], dtype=np.float32))
    df, log = pipeline.build_variables(*pipeline.load_inputs(d), S)
    v = df.set_index("bvd_id")
    r2 = 1 / math.sqrt(2)
    want = {
        # deepAI: F1 (0.9) and F4 (0.6); supAI: F1 (0.2) and F2 (0.3)
        "deepAI": [1, 0, 0, 1, 0], "supAI": [1, 1, 0, 0, 0], "AI": [1, 1, 0, 1, 0],
        # Eq. 2, deep adopters: DE111 has F1, F2, F3 with one adopter (F1); DE112 has F4, F5 with one (F4)
        "AI_reg": [0 / 2, 1 / 2, 1 / 2, 0 / 1, 1 / 1],
        # NACE 3-digit 620: F1, F2, F4 (two adopters); 471: F3, F5 (none)
        "AI_sec": [1 / 2, 2 / 2, 0.0, 1 / 2, 0.0],
        # after dropping the self-link and the duplicate: F1->F2, F2->F1, F3->F1, F3->F4, F5->F3
        # F1: edges with F2 (twice) and F3; F2: edges with F1 (twice); F3: F1, F4, F5; F4: F3; F5: F3
        "links_count": [3, 2, 3, 1, 1],
        "deepAIshare": [0 / 3, 2 / 2, 2 / 3, 0.0, 0.0],
        "supAIshare": [2 / 3, 2 / 2, 1 / 3, 0.0, 0.0],
        "deepAIrecshare": [0 / 3, 1 / 2, 0.0, 0.0, 0.0],
        "supAIrecshare": [1 / 3, 1 / 2, 0.0, 0.0, 0.0],
        # cosine of firm vectors: F1-F2 0, F1-F3 r2, F3-F4 r2, F3-F5 -r2; F5's mean -r2 clipped to 0
        "cogn_mean": [r2 / 2, 0.0, r2 / 3, r2, 0.0],
        # mean distance in degrees of longitude: 1.5, 1, 5/3, 2, 1; inverted min-max
        "geo_mean": [0.5, 1.0, 1 / 3, 0.0, 1.0],
        # AI network edges: F1-F2, F1-F3, F3-F4 (F3-F5 has no AI end); degrees 2, 1, 2, 1, 0 over max 2
        "degree_ai": [1.0, 0.5, 1.0, 0.5, 0.0],
        # betweenness on the tree F2-F1-F3-(F4, F5): F1 3 pairs, F3 5 pairs; over the maximum
        "betw_all": [0.6, 0.0, 1.0, 0.0, 0.0],
        # closeness 4/6, 4/9, 4/5, 4/8, 4/8, then min-max
        "close_all": [(4 / 6 - 4 / 9) / (4 / 5 - 4 / 9), 0.0, 1.0, (0.5 - 4 / 9) / (4 / 5 - 4 / 9),
                      (0.5 - 4 / 9) / (4 / 5 - 4 / 9)],
        "lnsize": [math.log(10), 0.0, math.log(3), math.log(100), math.log(5)],
        "lnage": [math.log(10), math.log(22), math.log(3), math.log(100), math.log(5)],
        "urban_d": [1, 0, 1, 0, 1],
    }
    for var, vals in want.items():
        for fid, w in zip(["F1", "F2", "F3", "F4", "F5"], vals):
            check("toy %s %s" % (var, fid), float(v.loc[fid, var]), float(w), 1e-6)
    sys.path.remove(code_dir)


# ------------------------------------------------------------------ 2. independent loops on the made-up files
def independent(inputs, fv_path, threshold=0.5):
    firms = pd.read_csv(os.path.join(inputs, "firms.csv"), dtype={"bvd_id": str, "nuts3": str, "nace4": str})
    paras = pd.read_csv(os.path.join(inputs, "paragraphs.csv"), dtype={"bvd_id": str})
    links = pd.read_csv(os.path.join(inputs, "links.csv"), dtype=str)
    fv = pd.read_csv(fv_path, dtype={"bvd_id": str, "nuts3": str, "nace4": str}).set_index("bvd_id")
    ids = list(firms["bvd_id"])
    deep, sup = defaultdict(int), defaultdict(int)
    for b, p in zip(paras["bvd_id"], paras["p_deep"]):
        if p >= threshold:
            deep[b] = 1
        else:
            sup[b] = 1
    # Eq. 2 by loops
    reg_n, reg_a, sec_n, sec_a = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(int)
    for b, r, s in zip(firms["bvd_id"], firms["nuts3"], firms["nace4"]):
        reg_n[r] += 1
        reg_a[r] += deep[b]
        sec_n[s[:3]] += 1
        sec_a[s[:3]] += deep[b]
    bad = defaultdict(int)
    for b, r, s in zip(firms["bvd_id"], firms["nuts3"], firms["nace4"]):
        ar = (reg_a[r] - deep[b]) / (reg_n[r] - 1) if reg_n[r] > 1 else 0.0
        asec = (sec_a[s[:3]] - deep[b]) / (sec_n[s[:3]] - 1) if sec_n[s[:3]] > 1 else 0.0
        bad["deepAI"] += fv.at[b, "deepAI"] != deep[b]
        bad["AI_reg"] += abs(fv.at[b, "AI_reg"] - ar) > 1e-9
        bad["AI_sec"] += abs(fv.at[b, "AI_sec"] - asec) > 1e-9
    # links by loops
    known = set(ids)
    edges = set()
    for s, t in zip(links["source_bvd_id"], links["target_bvd_id"]):
        if s in known and t in known and s != t:
            edges.add((s, t))
    tot, dsh, rsh = defaultdict(int), defaultdict(int), defaultdict(int)
    nb = defaultdict(set)
    for s, t in edges:
        tot[s] += 1
        tot[t] += 1
        dsh[s] += deep[t]
        dsh[t] += deep[s]
        nb[s].add(t)
        nb[t].add(s)
        if (t, s) in edges and s < t:
            rsh[s] += deep[t]
            rsh[t] += deep[s]
    ai = {b: int(deep[b] or sup[b]) for b in ids}
    hdeg = defaultdict(int)
    for a in nb:
        for c in nb[a]:
            if ai[a] or ai[c]:
                hdeg[a] += 1
    mx = max(hdeg.values())
    # geo by loops (haversine)
    geo = {b: (la, lo) for b, la, lo in zip(firms["bvd_id"], firms["lat"], firms["lon"]) if not np.isnan(la)}
    meand = {}
    for a in nb:
        if a in geo:
            ds = []
            for c in nb[a]:
                if c in geo:
                    (p1, l1), (p2, l2) = geo[a], geo[c]
                    p1, p2, dl = math.radians(p1), math.radians(p2), math.radians(l2 - l1)
                    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
                    ds.append(2 * 6371.0088 * math.asin(math.sqrt(h)))
            if ds:
                meand[a] = sum(ds) / len(ds)
    lo, hi = min(meand.values()), max(meand.values())
    for b in ids:
        t = tot[b]
        bad["deepAIshare"] += abs(fv.at[b, "deepAIshare"] - (dsh[b] / t if t else 0.0)) > 1e-9
        bad["deepAIrecshare"] += abs(fv.at[b, "deepAIrecshare"] - (rsh[b] / t if t else 0.0)) > 1e-9
        bad["degree_ai"] += abs(fv.at[b, "degree_ai"] - hdeg[b] / mx) > 1e-9
        g = 1 - (meand[b] - lo) / (hi - lo) if b in meand else float("nan")
        same = (math.isnan(g) and pd.isna(fv.at[b, "geo_mean"])) or abs(fv.at[b, "geo_mean"] - g) < 1e-9
        bad["geo_mean"] += not same
    # cognitive proximity by loops on a sample of 300 linked firms
    sidx = pd.read_csv(os.path.join(inputs, "subpage_index.csv"), dtype={"bvd_id": str})
    vec = np.load(os.path.join(inputs, "subpage_vectors.npy")).astype(np.float64)
    rows = defaultdict(list)
    for i, b in enumerate(sidx["bvd_id"]):
        rows[b].append(i)
    fvec = {b: vec[r].mean(axis=0) for b, r in rows.items()}
    sample = sorted(nb)[:300]
    for a in sample:
        if a not in fvec:
            continue
        cs = [float(fvec[a] @ fvec[c] / np.linalg.norm(fvec[a]) / np.linalg.norm(fvec[c])) for c in nb[a] if c in fvec]
        if cs:
            want = min(max(sum(cs) / len(cs), 0.0), 1.0)
            bad["cogn_mean (300 firms)"] += abs(fv.at[a, "cogn_mean"] - want) > 1e-9
    for k in ["deepAI", "AI_reg", "AI_sec", "deepAIshare", "deepAIrecshare", "degree_ai", "geo_mean",
              "cogn_mean (300 firms)"]:
        check("independent loops: firms that differ, %s" % k, float(bad[k]), 0.0)
    return nb


# ------------------------------------------------------------------ 2b. centralities by plain loops (added at the second check)
def centralities(nb, fv_path, run):
    """Closeness on the largest component (breadth-first search) and exact betweenness (Brandes), both by plain
    loops, against firm_variables.csv. Betweenness is compared only when the run used the exact version."""
    from collections import deque
    fv = pd.read_csv(fv_path, dtype={"bvd_id": str}).set_index("bvd_id")
    ch = pd.read_csv(os.path.join(run, "choices.tsv"), sep="\t", dtype=str, keep_default_na=False).set_index("switch")["value"]
    nodes = sorted(nb)
    seen, big = set(), []
    for s in nodes:
        if s in seen:
            continue
        comp, q = [s], deque([s])
        seen.add(s)
        while q:
            v = q.popleft()
            for w in nb[v]:
                if w not in seen:
                    seen.add(w)
                    comp.append(w)
                    q.append(w)
        if len(comp) > len(big):
            big = comp
    cl = {}
    for s in big:
        dist, q = {s: 0}, deque([s])
        while q:
            v = q.popleft()
            for w in nb[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    q.append(w)
        cl[s] = (len(big) - 1) / sum(dist.values())
    lo, hi = min(cl.values()), max(cl.values())
    bad = sum(abs(fv.at[b, "close_all"] - (cl[b] - lo) / (hi - lo)) > 1e-9 for b in big)
    check("independent loops: firms that differ, close_all (largest component)", float(bad), 0.0)
    check("independent loops: firms with close_all = largest component", float(fv["close_all"].notna().sum()),
          float(len(big)))
    if str(ch.get("BETWEENNESS_K")) != "None":
        return
    cb = dict.fromkeys(nodes, 0.0)
    for s in nodes:
        order, pred, sig, dist = [], defaultdict(list), defaultdict(int), {s: 0}
        sig[s] = 1
        q = deque([s])
        while q:
            v = q.popleft()
            order.append(v)
            for w in nb[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    q.append(w)
                if dist[w] == dist[v] + 1:
                    sig[w] += sig[v]
                    pred[w].append(v)
        delta = defaultdict(float)
        while order:
            w = order.pop()
            for v in pred[w]:
                delta[v] += sig[v] / sig[w] * (1 + delta[w])
            if w != s:
                cb[w] += delta[w]
    mx = max(cb.values())
    bad = sum(abs(fv.at[b, "betw_all"] - cb[b] / mx) > 1e-9 for b in nodes)
    check("independent loops: firms that differ, betw_all (exact)", float(bad), 0.0)


# ------------------------------------------------------------------ 3, 4, 5
A38_CUTS = [0, 3, 9, 12, 15, 18, 19, 20, 21, 23, 25, 26, 27, 28, 30, 33, 35, 39, 43, 47, 53, 56, 60, 61, 63, 66,
            68, 71, 72, 75, 82, 84, 85, 86, 88, 93, 96, 98, 99]  # upper division of each A*38 group (Eurostat)


def sample_frame(fv):
    need = ["deepAI", "AI_sec", "AI_reg", "supAIshare", "deepAIshare", "supAIrecshare", "deepAIrecshare",
            "cogn_mean", "geo_mean", "lnsize", "lnage", "InnoProb", "urban_d", "degree_ai", "betw_all"]
    d = fv[fv["links_count"] > 0].dropna(subset=need).copy()
    div = d["nace4"].str[:2].astype(int)
    d["a38"] = np.searchsorted(A38_CUTS, div.values)  # group number 1 to 38
    d["nuts1"] = d["nuts3"].str[:3]
    return d


def design_count(fv, fits):
    d = sample_frame(fv)
    k_want = 1 + 10 + (d["a38"].nunique() - 1) + (d["nuts1"].nunique() - 1)
    k_got = float(fits.loc[fits["column"] == 4, "k"].iloc[0])
    check("column 4 parameter count (constant, 10 terms, A*38 and NUTS1 dummies)", k_got, float(k_want))
    check("column 4 N (firms with links and complete variables)", float(fits.loc[fits["column"] == 4, "N"].iloc[0]),
          float(len(d)))


def r_check(fv_path, tab):
    rcode = r"""
args <- commandArgs(TRUE)
suppressMessages({library(sandwich)})
fv <- read.csv(args[1], colClasses = c(bvd_id = "character", nuts3 = "character", nace4 = "character"))
need <- c("deepAI","AI_sec","AI_reg","supAIshare","deepAIshare","supAIrecshare","deepAIrecshare","cogn_mean",
          "geo_mean","lnsize","lnage","InnoProb","urban_d","degree_ai","betw_all")
d <- fv[fv$links_count > 0 & complete.cases(fv[, need]), ]
cuts <- c(0,3,9,12,15,18,19,20,21,23,25,26,27,28,30,33,35,39,43,47,53,56,60,61,63,66,68,71,72,75,82,84,85,86,88,93,96,98,99)
d$a38 <- factor(findInterval(as.integer(substr(d$nace4, 1, 2)) - 1e-9, cuts) + 1)
d$nuts1 <- factor(substr(d$nuts3, 1, 3))
m <- glm(deepAI ~ AI_sec + AI_reg + supAIshare + deepAIshare + cogn_mean + geo_mean + lnsize + lnage +
         InnoProb + urban_d + a38 + nuts1, family = binomial, data = d, control = list(maxit = 100, epsilon = 1e-12))
se <- sqrt(diag(sandwich(m)))
for (v in c("AI_sec","AI_reg","deepAIshare")) cat(v, coef(m)[v], se[v], "\n")
cat("LL", as.numeric(logLik(m)), "\n")
"""
    f = tempfile.NamedTemporaryFile("w", suffix=".R", delete=False)
    f.write(rcode)
    f.close()
    out = subprocess.run(["Rscript", f.name, fv_path], capture_output=True, text=True)
    if out.returncode != 0:
        check("R glm ran", 0.0, 1.0)
        print(out.stderr[-2000:])
        return
    got = {}
    for line in out.stdout.strip().splitlines():
        p = line.split()
        got[p[0]] = [float(x) for x in p[1:]]
    t4 = tab[tab["column"] == 4].set_index("term")
    for v in ["AI_sec", "AI_reg", "deepAIshare"]:
        check("R glm column 4 coefficient %s" % v, float(t4.loc[v, "coef"]), got[v][0], 1e-4)
        check("R sandwich HC0 column 4 s.e. %s" % v, float(t4.loc[v, "se"]), got[v][1], 1e-4)
    return got["LL"][0]


def signs(tab):
    for col, term in [(3, "AI_sec"), (3, "AI_reg"), (4, "deepAIshare"), (10, "degree_ai")]:
        r = tab[(tab["column"] == col) & (tab["term"] == term)]
        z = float(r["z"].iloc[0]) if len(r) else float("nan")
        check("built-in effect recovered, column %d %s: z above 2" % (col, term), float(z > 2), 1.0)


def main():
    code_dir, inputs, run = sys.argv[1:4]
    out_file = sys.argv[4] if len(sys.argv) > 4 else None
    toy(os.path.abspath(code_dir))
    fv_path = os.path.join(run, "firm_variables.csv")
    fv = pd.read_csv(fv_path, dtype={"bvd_id": str, "nuts3": str, "nace4": str})
    tab = pd.read_csv(os.path.join(run, "table4.tsv"), sep="\t")
    fits = pd.read_csv(os.path.join(run, "fit.tsv"), sep="\t")
    nb = independent(inputs, fv_path)
    centralities(nb, fv_path, run)
    design_count(fv, fits)
    ll_r = r_check(fv_path, tab)
    if ll_r is not None:
        check("R glm column 4 log likelihood", float(fits.loc[fits["column"] == 4, "LL"].iloc[0]), ll_r, 1e-6)
    signs(tab)
    lines = []
    for name, got, want, ok in RESULTS:
        lines.append("%s\t%s\t%s\t%s" % ("PASS" if ok else "FAIL", name, got, want))
    text = "result\tcheck\tours\texpected\n" + "\n".join(lines) + "\n"
    if out_file:
        open(out_file, "w").write(text)
    n_fail = sum(not r[3] for r in RESULTS)
    print("%d checks, %d failed" % (len(RESULTS), n_fail))
    for line in lines:
        if line.startswith("FAIL"):
            print(line)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
