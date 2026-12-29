"""Made-up input files shaped like the authors' records (no real firm, no printed result).

python3 test/make_fixtures.py <out folder> [--firms 24000] [--seed 3108]

Shapes follow the paper: firms of Germany, Austria and Switzerland with ORBIS-like ids, NUTS3 and NACE Rev.2
4-digit codes (section 3.1.1, Table 1); keyword paragraphs with the classifier's probability of deep AI
knowledge (supplement pp.2-5); directed within-sample firm hyperlinks with reciprocal pairs, duplicates and a
few self-links (section 3.2.2.3); sub-page vectors of 384 dimensions (supplement p.4). Blanks: some firms
without geocode or vectors, as Table 3 has fewer values for cogn_mean and geo_mean.
Departure, stated: the made-up share of deep AI firms is about 8 percent (paper: 1.5 percent), so that a logit
with about 56 sector and region dummies can be fitted at this modest size.
Known effects built in: AI is more likely in some NUTS3 regions and NACE groups, and AI-positive firms link to
each other more often than to other firms. The tests check that the chain recovers the positive signs.
"""
import argparse
import os

import numpy as np
import pandas as pd

NUTS1 = ["DE1", "DE2", "DE3", "DE4", "DE5", "DE6", "DE7", "DE8", "DE9", "DEA", "DEB", "DEC", "DED", "DEE",
         "DEF", "DEG", "AT1", "AT2", "AT3", "CH0"]
# division: (weight in the register, AI effect of the division)
DIVS = {1: (1.0, -1.0), 10: (1.5, -0.5), 20: (0.4, 0.3), 25: (2.0, -0.2), 26: (0.6, 1.3), 27: (0.5, 0.6),
        28: (1.2, 0.6), 29: (0.3, 0.8), 33: (0.8, 0.0), 35: (0.5, 0.2), 38: (0.4, -0.3), 41: (2.5, -0.8),
        43: (7.0, -1.0), 45: (3.0, -0.4), 46: (6.0, 0.0), 47: (9.0, -0.3), 49: (2.5, -0.2), 52: (1.0, 0.2),
        55: (2.0, -0.9), 56: (4.0, -1.1), 58: (0.6, 0.6), 62: (3.0, 1.9), 63: (0.8, 1.6), 64: (1.0, 0.7),
        66: (1.5, 0.3), 68: (5.0, -0.4), 69: (3.0, -0.2), 70: (4.0, 0.9), 71: (4.0, 0.5), 72: (0.6, 1.4),
        73: (1.5, 0.6), 74: (1.5, 0.2), 77: (0.7, -0.2), 78: (0.5, 0.3), 82: (1.5, 0.0), 84: (0.2, -0.3),
        85: (1.5, 0.2), 86: (3.0, -0.4), 87: (1.0, -0.8), 90: (1.0, -0.3), 93: (1.0, -0.5), 94: (0.8, -0.4),
        96: (3.0, -1.0), 97: (0.1, -1.0), 99: (0.05, 0.0)}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--firms", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=3108)
    ap.add_argument("--dim", type=int, default=384)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    N = a.firms

    # regions: NUTS1 -> NUTS2 -> NUTS3, with centres in the DACH box
    nuts3, centre, reff = [], {}, {}
    for n1 in NUTS1:
        lat0, lon0 = rng.uniform(46.5, 54.5), rng.uniform(6.5, 16.5)
        for j in range(1, rng.integers(2, 5)):
            n2 = n1 + "%d" % j if n1 != "CH0" else "CH0%d" % j
            for k in range(1, rng.integers(2, 5)):
                code = (n2 + "%d" % k)[:5]
                nuts3.append(code)
                centre[code] = (lat0 + rng.normal(0, 0.4), lon0 + rng.normal(0, 0.5))
                reff[code] = rng.normal(0, 0.8) + (1.0 if rng.random() < 0.08 else 0.0)  # a few hotspots
    nuts3 = sorted(set(nuts3))
    size = rng.pareto(1.2, len(nuts3)) + 1
    region = rng.choice(nuts3, N, p=size / size.sum())

    # sectors: division -> 3-digit group -> 4-digit class
    divs = list(DIVS)
    w = np.array([DIVS[d][0] for d in divs])
    div = rng.choice(divs, N, p=w / w.sum())
    grp = rng.integers(1, 4, N)
    cls = rng.integers(0, 3, N)
    nace4 = np.array(["%02d%d%d" % (d, g, c) for d, g, c in zip(div, grp, cls)])
    geff3 = {k: rng.normal(0, 0.6) for k in sorted(set(s[:3] for s in nace4))}

    country = np.array([r[:2] for r in region])
    num = rng.choice(10 ** 8, N, replace=False)
    bvd = np.array([("CHE" if c == "CH" else c) + "%08d" % n for c, n in zip(country, num)])
    employees = np.ceil(np.exp(rng.normal(1.6, 1.4, N))).astype(int)
    age = 3 + np.floor(rng.gamma(1.4, 17, N)).astype(int)
    founding = 2022 - age
    urban_reg = {r: rng.random() < 0.35 for r in nuts3}
    pop = np.round(np.exp(rng.normal(9.6, 1.3, N) + np.array([1.6 if urban_reg[r] else 0 for r in region])))
    lat = np.array([centre[r][0] for r in region]) + rng.normal(0, 0.12, N)
    lon = np.array([centre[r][1] for r in region]) + rng.normal(0, 0.15, N)
    blank_geo = rng.random(N) < 0.02
    lat[blank_geo] = np.nan
    lon[blank_geo] = np.nan
    inno = np.clip(rng.beta(2.2, 5.5, N), 0.04, 0.92)

    eta = (-4.4 + np.array([reff[r] for r in region]) + np.array([DIVS[d][1] for d in div])
           + np.array([geff3[s[:3]] for s in nace4]) + 0.22 * np.log(employees) + 3.0 * inno
           + rng.normal(0, 0.5, N))
    deep = rng.random(N) < sigmoid(eta)
    sup = rng.random(N) < sigmoid(eta - 0.4)
    ai = deep | sup

    firms = pd.DataFrame({"bvd_id": bvd, "country": country, "nuts3": region, "nace4": nace4,
                          "employees": employees, "founding_year": founding, "municipality_pop": pop.astype(int),
                          "lat": np.round(lat, 5), "lon": np.round(lon, 5), "InnoProb": np.round(inno, 4)})
    order = np.argsort(bvd)
    firms = firms.iloc[order].reset_index(drop=True)
    deep, sup, ai, region_o, div_o = deep[order], sup[order], ai[order], region[order], div[order]
    emp_o = employees[order]
    bvd = firms["bvd_id"].values
    firms.to_csv(os.path.join(a.out, "firms.csv"), index=False)

    # paragraphs: deep firms have at least one paragraph scored >= 0.5; superficial-only firms none
    rows = []
    for i in np.flatnonzero(ai):
        ps = []
        if deep[i]:
            ps += list(rng.beta(6, 2, rng.integers(1, 4)))
        if sup[i]:
            ps += list(rng.beta(2, 6, rng.integers(1, 4)) * 0.98)
        if not deep[i]:
            ps = [min(p, 0.49) for p in ps]
        for j, p in enumerate(ps):
            rows.append((bvd[i], "%s_p%02d" % (bvd[i], j + 1), round(float(p), 4)))
    pd.DataFrame(rows, columns=["bvd_id", "paragraph_id", "p_deep"]).to_csv(
        os.path.join(a.out, "paragraphs.csv"), index=False)

    # hyperlinks: about a third of firms have links; same region or division more likely; AI firms prefer AI firms
    linker = rng.random(N) < sigmoid(-1.6 + 0.25 * np.log(emp_o) + 1.0 * ai)
    L = np.flatnonzero(linker)  # links stay inside the linked firms (about a third, as 380,805 of 1,140,494)
    by_reg = pd.Series(L).groupby(region_o[L]).apply(np.array).to_dict()
    by_div = pd.Series(L).groupby(div_o[L]).apply(np.array).to_dict()
    ai_L = L[ai[L]]
    edges = []
    for i in L:
        for _ in range(1 + min(int(rng.pareto(1.3) * 2), 80)):
            u = rng.random()
            if ai[i] and u < 0.35:
                j = rng.choice(ai_L)
            elif u < 0.6:
                j = rng.choice(by_reg[region_o[i]])
            elif u < 0.85:
                j = rng.choice(by_div[div_o[i]])
            else:
                j = rng.choice(L)
            edges.append((i, j))
            if rng.random() < 0.25:
                edges.append((j, i))  # reciprocal
    # small components outside the main one (the paper's largest component holds 331,462 of 380,805)
    rest = rng.permutation(np.flatnonzero(~linker))[: max(2, N // 60) * 2]
    for i, j in rest.reshape(-1, 2):
        edges.append((i, j))
    e = np.array(edges)
    dup = e[rng.random(len(e)) < 0.03]
    selfl = np.flatnonzero(rng.random(N) < 0.003)
    e = np.vstack([e, dup, np.c_[selfl, selfl]])
    links = pd.DataFrame({"source_bvd_id": bvd[e[:, 0]], "target_bvd_id": bvd[e[:, 1]]})
    links = links.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    links.to_csv(os.path.join(a.out, "links.csv"), index=False)

    # sub-page vectors: a common part, a part of the division, a part of the firm
    has_vec = rng.random(N) > 0.03
    common = rng.normal(0, 1, a.dim)
    dvec = {d: rng.normal(0, 1, a.dim) for d in divs}
    idx, vecs = [], []
    for i in np.flatnonzero(has_vec):
        f = 1.2 * common + dvec[div_o[i]] + rng.normal(0, 1.0, a.dim)
        for s in range(rng.integers(1, 4)):
            idx.append((bvd[i], "%s/page%d" % (bvd[i], s)))
            vecs.append(f + rng.normal(0, 0.7, a.dim))
    pd.DataFrame(idx, columns=["bvd_id", "subpage"]).to_csv(os.path.join(a.out, "subpage_index.csv"), index=False)
    np.save(os.path.join(a.out, "subpage_vectors.npy"), np.array(vecs, dtype=np.float32))
    print("firms %d, deep %.3f, AI %.3f, links %d, paragraphs %d, sub-pages %d"
          % (N, deep.mean(), ai.mean(), len(links), len(rows), len(idx)))


if __name__ == "__main__":
    main()
