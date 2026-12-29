"""From firm records to Table 4 of Dahlke et al. (2024), Research Policy 53(2), 104917.

Steps (section of the paper):
  1-2  paragraph classes and firm flags deepAI, supAI, AI            (3.1.1, 3.2.2.1; supplement pp.2-5)
  3    mimetic pressure AI_reg, AI_sec, Eq. 2                         (3.2.2.2)
  4    link shares supAIshare, deepAIshare and the reciprocal ones   (3.2.2.3)
  5-6  cognitive and geographic proximity, Eq. 4                     (3.2.2.4)
  7    degree_ai, betw_all, close_all                                (3.2.2.5)
  8    controls lnsize, lnage, urban_d, InnoProb                     (Table 1)
  9-11 sample and logit of Eq. 1 with sector and region terms        (3.2.1, Table 4)
Every open choice is a switch in settings.py.
"""
import warnings

import numpy as np
import pandas as pd

from settings import COLUMNS, OUTCOME, AME_TERMS, NACE_SECTIONS, NACE_A38

FIRM_COLS = ["bvd_id", "country", "nuts3", "nace4", "employees", "founding_year",
             "municipality_pop", "lat", "lon", "InnoProb"]


# ---------------------------------------------------------------- inputs
def load_inputs(folder):
    import os
    need = ["firms.csv", "paragraphs.csv", "links.csv", "subpage_index.csv", "subpage_vectors.npy"]
    missing = [f for f in need if not os.path.exists(os.path.join(folder, f))]
    if missing:
        raise SystemExit("Missing input file(s) in %s: %s" % (folder, ", ".join(missing)))
    firms = pd.read_csv(os.path.join(folder, "firms.csv"), dtype={"bvd_id": str, "nuts3": str, "nace4": str})
    lack = [c for c in FIRM_COLS if c not in firms.columns]
    if lack:
        raise SystemExit("firms.csv lacks column(s): " + ", ".join(lack))
    if firms["bvd_id"].duplicated().any():
        raise SystemExit("firms.csv: duplicated bvd_id")
    paras = pd.read_csv(os.path.join(folder, "paragraphs.csv"), dtype={"bvd_id": str})
    links = pd.read_csv(os.path.join(folder, "links.csv"), dtype={"source_bvd_id": str, "target_bvd_id": str})
    sidx = pd.read_csv(os.path.join(folder, "subpage_index.csv"), dtype={"bvd_id": str})
    vecs = np.load(os.path.join(folder, "subpage_vectors.npy"))
    if len(sidx) != vecs.shape[0]:
        raise SystemExit("subpage_index.csv and subpage_vectors.npy differ in rows")
    return firms, paras, links, sidx, vecs


# ---------------------------------------------------------------- steps 1-2
def firm_flags(firms, paras, S):
    p = paras.copy()
    if "p_deep" in p.columns:
        p["deep"] = (p["p_deep"] >= S["DEEP_THRESHOLD"]).astype(int)
    elif "label" in p.columns:
        p["deep"] = (p["label"].str.lower() == "deep").astype(int)
    else:
        raise SystemExit("paragraphs.csv needs a p_deep or a label column")
    p["sup"] = 1 - p["deep"]
    g = p.groupby("bvd_id")
    if S["FIRM_RULE"] == "any":
        deep = g["deep"].max()
    elif S["FIRM_RULE"] == "majority":
        deep = (g["deep"].mean() > 0.5).astype(int)
    else:
        raise ValueError(S["FIRM_RULE"])
    sup = g["sup"].max()
    out = pd.DataFrame({"bvd_id": firms["bvd_id"]})
    out["deepAI"] = out["bvd_id"].map(deep).fillna(0).astype(int)
    out["supAI"] = out["bvd_id"].map(sup).fillna(0).astype(int)
    out["AI"] = ((out["deepAI"] + out["supAI"]) > 0).astype(int)
    unknown = set(p["bvd_id"]) - set(firms["bvd_id"])
    return out, len(unknown)


# ---------------------------------------------------------------- step 3
def leave_one_out_rate(cell, flag, S):
    n = cell.map(cell.value_counts())
    a = flag.groupby(cell).transform("sum")
    if S["MIM_LEAVE_ONE_OUT"]:
        num, den = a - flag, n - 1
    else:
        num, den = a, n
    rate = num / den.replace(0, np.nan)
    return rate.fillna(S["SINGLETON_RATE"])


def mimetic(df, S):
    flag = df["deepAI"] if S["MIM_ADOPTER"] == "deep" else df["AI"]
    region = region_code(df["nuts3"], S["REGION_UNIT"])
    sector = df["nace4"].str[: S["SECTOR_DIGITS"]]
    return leave_one_out_rate(region, flag, S), leave_one_out_rate(sector, flag, S)


# ---------------------------------------------------------------- step 4
def clean_links(links, ids, S):
    e = links[["source_bvd_id", "target_bvd_id"]].dropna().copy()
    known = set(ids)
    n_unknown = int((~e["source_bvd_id"].isin(known) | ~e["target_bvd_id"].isin(known)).sum())
    e = e[e["source_bvd_id"].isin(known) & e["target_bvd_id"].isin(known)]
    if S["DROP_SELF_LINKS"]:
        e = e[e["source_bvd_id"] != e["target_bvd_id"]]
    if S["DEDUPE_LINKS"]:
        e = e.drop_duplicates()
    return e.reset_index(drop=True), n_unknown


def undirected_pairs(e):
    a = np.where(e["source_bvd_id"] < e["target_bvd_id"], e["source_bvd_id"], e["target_bvd_id"])
    b = np.where(e["source_bvd_id"] < e["target_bvd_id"], e["target_bvd_id"], e["source_bvd_id"])
    u = pd.DataFrame({"a": a, "b": b, "fwd": (e["source_bvd_id"] < e["target_bvd_id"]).astype(int).values})
    u = u[u["a"] != u["b"]]
    u["bwd"] = 1 - u["fwd"]
    cnt = u.groupby(["a", "b"])[["fwd", "bwd"]].sum().reset_index()
    cnt["n_dir"] = cnt["fwd"] + cnt["bwd"]          # directed edges in the pair
    cnt["rec"] = ((cnt["fwd"] > 0) & (cnt["bwd"] > 0)).astype(int)  # links both ways
    return cnt[["a", "b", "n_dir", "rec"]]


def link_shares(df, e, S):
    deep = dict(zip(df["bvd_id"], df["deepAI"]))
    sup_flag = df["supAI"] * (1 - df["deepAI"]) if S["SUP_EXCLUDES_DEEP"] else df["supAI"]
    sup = dict(zip(df["bvd_id"], sup_flag))
    pairs = undirected_pairs(e)
    rec = pairs[pairs["rec"] == 1]
    # each firm's view of its ties: (firm, other, number of directed edges, reciprocal)
    half = pd.concat([
        pd.DataFrame({"firm": pairs["a"], "other": pairs["b"], "n_dir": pairs["n_dir"], "rec": pairs["rec"]}),
        pd.DataFrame({"firm": pairs["b"], "other": pairs["a"], "n_dir": pairs["n_dir"], "rec": pairs["rec"]}),
    ], ignore_index=True)
    half["o_deep"] = half["other"].map(deep)
    half["o_sup"] = half["other"].map(sup)
    w = half["n_dir"] if S["LINK_COUNTING"] == "directed" else 1
    if S["LINK_COUNTING"] not in ("directed", "neighbours"):
        raise ValueError(S["LINK_COUNTING"])
    half["w"] = w
    half["deep_w"] = half["o_deep"] * half["w"]
    half["sup_w"] = half["o_sup"] * half["w"]
    half["rec_deep"] = half["o_deep"] * half["rec"]
    half["rec_sup"] = half["o_sup"] * half["rec"]
    g = half.groupby("firm")[["w", "deep_w", "sup_w", "rec_deep", "rec_sup"]].sum()
    out = pd.DataFrame({"bvd_id": df["bvd_id"]})
    tot = out["bvd_id"].map(g["w"]).fillna(0)
    out["links_count"] = tot
    for name, col in [("deepAIshare", "deep_w"), ("supAIshare", "sup_w"),
                      ("deepAIrecshare", "rec_deep"), ("supAIrecshare", "rec_sup")]:
        num = out["bvd_id"].map(g[col]).fillna(0)
        out[name] = np.where(tot > 0, num / tot.replace(0, 1), 0.0)
    return out, pairs, len(rec)


# ---------------------------------------------------------------- steps 5-6
def firm_vectors(sidx, vecs):
    v = pd.DataFrame(vecs.astype(np.float64))
    v["bvd_id"] = sidx["bvd_id"].values
    m = v.groupby("bvd_id").mean()
    return m  # one mean vector per firm (section 3.2.2.4)


def cognitive(df, pairs, fv, S):
    unit = fv.values / np.linalg.norm(fv.values, axis=1, keepdims=True)
    pos = pd.Series(np.arange(len(fv)), index=fv.index)
    p = pairs[pairs["a"].isin(pos.index) & pairs["b"].isin(pos.index)]
    cos = np.einsum("ij,ij->i", unit[pos[p["a"]].values], unit[pos[p["b"]].values])
    val = cos if S["COGN_FORM"] == "similarity" else 1.0 - cos
    half = pd.DataFrame({"firm": np.r_[p["a"].values, p["b"].values], "v": np.r_[val, val]})
    m = half.groupby("firm")["v"].mean()
    out = df["bvd_id"].map(m)
    if S["COGN_NORMALISE"] == "clip":
        out = out.clip(0, 1)
    elif S["COGN_NORMALISE"] == "minmax":
        out = (out - out.min()) / (out.max() - out.min())
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(h))


def geographic(df, pairs, S):
    geo = df.set_index("bvd_id")[["lat", "lon"]].dropna()
    p = pairs[pairs["a"].isin(geo.index) & pairs["b"].isin(geo.index)]
    d = haversine_km(geo.loc[p["a"], "lat"].values, geo.loc[p["a"], "lon"].values,
                     geo.loc[p["b"], "lat"].values, geo.loc[p["b"], "lon"].values)
    if S["GEO_NORMALISE"] == "pair_max":
        d = 1.0 - d / d.max()
    half = pd.DataFrame({"firm": np.r_[p["a"].values, p["b"].values], "v": np.r_[d, d]})
    m = df["bvd_id"].map(half.groupby("firm")["v"].mean())
    if S["GEO_NORMALISE"] == "firm_minmax":
        m = 1.0 - (m - m.min()) / (m.max() - m.min())
    elif S["GEO_NORMALISE"] != "pair_max":
        raise ValueError(S["GEO_NORMALISE"])
    return m


# ---------------------------------------------------------------- step 7
def network(df, pairs, S):
    import networkx as nx
    G = nx.Graph()
    G.add_edges_from(zip(pairs["a"], pairs["b"]))
    ai = dict(zip(df["bvd_id"], df["AI"]))
    if S["AI_NETWORK_RULE"] != "edge_touches_ai":
        raise ValueError(S["AI_NETWORK_RULE"])
    H = nx.Graph()
    H.add_edges_from((a, b) for a, b in zip(pairs["a"], pairs["b"]) if ai[a] == 1 or ai[b] == 1)
    deg = pd.Series(dict(H.degree()), dtype=float)
    if S["DEGREE_NORMALISE"] == "max":
        deg = deg / deg.max() if len(deg) else deg
    else:
        deg = deg / (H.number_of_nodes() - 1)
    if S["BETWEENNESS_NORMALISE"] == "networkx":
        bt = pd.Series(nx.betweenness_centrality(G, k=S["BETWEENNESS_K"], normalized=True, seed=1))
    else:
        bt = pd.Series(nx.betweenness_centrality(G, k=S["BETWEENNESS_K"], normalized=False, seed=1))
        bt = bt / bt.max() if bt.max() > 0 else bt
    comp = max(nx.connected_components(G), key=len) if G.number_of_nodes() else set()
    C = G.subgraph(comp)
    cl = pd.Series(nx.closeness_centrality(C), dtype=float)
    if S["CLOSENESS_NORMALISE"] == "minmax" and len(cl):
        cl = (cl - cl.min()) / (cl.max() - cl.min())
    out = pd.DataFrame({"bvd_id": df["bvd_id"]})
    out["degree_ai"] = out["bvd_id"].map(deg).fillna(0.0)
    out["betw_all"] = out["bvd_id"].map(bt)  # missing for firms with no link
    out["close_all"] = out["bvd_id"].map(cl)  # missing outside the largest component
    stats = {"nodes_all": G.number_of_nodes(), "edges_all": G.number_of_edges(),
             "nodes_ai": H.number_of_nodes(), "edges_ai": H.number_of_edges(), "largest_component": len(comp)}
    return out, stats


# ---------------------------------------------------------------- step 8
def controls(firms, S):
    out = pd.DataFrame({"bvd_id": firms["bvd_id"]})
    out["lnsize"] = np.log(firms["employees"].where(firms["employees"] > 0))
    age = S["REFERENCE_YEAR"] - firms["founding_year"]
    out["lnage"] = np.log(age.where(age > 0))
    out["urban_d"] = (firms["municipality_pop"] >= S["URBAN_POP"]).astype(int).where(firms["municipality_pop"].notna())
    out["InnoProb"] = firms["InnoProb"]
    return out


# ---------------------------------------------------------------- variables, all steps
def build_variables(firms, paras, links, sidx, vecs, S):
    log = {}
    flags, log["paragraph_firms_not_in_firms_file"] = firm_flags(firms, paras, S)
    df = firms[["bvd_id", "nuts3", "nace4"]].merge(flags, on="bvd_id", how="left", validate="1:1")
    df["AI_reg"], df["AI_sec"] = mimetic(df, S)
    e, log["links_with_unknown_firm"] = clean_links(links, df["bvd_id"], S)
    sh, pairs, log["reciprocal_pairs"] = link_shares(df, e, S)
    df = df.merge(sh, on="bvd_id", how="left", validate="1:1")
    fv = firm_vectors(sidx, vecs)
    df["cogn_mean"] = cognitive(df, pairs, fv, S)
    geo_df = df[["bvd_id"]].merge(firms[["bvd_id", "lat", "lon"]], on="bvd_id", validate="1:1")
    df["geo_mean"] = geographic(geo_df, pairs, S).values
    net, stats = network(df, pairs, S)
    df = df.merge(net, on="bvd_id", how="left", validate="1:1")
    df = df.merge(controls(firms, S), on="bvd_id", how="left", validate="1:1")
    log.update(stats)
    log["firms"] = len(df)
    log["directed_links"] = len(e)
    return df, log


# ---------------------------------------------------------------- steps 9-11
def division_to(group_list, div):
    for name, lo, hi in group_list:
        if lo <= div <= hi:
            return name
    return np.nan


def region_code(nuts3, unit):
    n = {"country": 2, "nuts1": 3, "nuts2": 4, "nuts3": 5}
    if unit == "none":
        return pd.Series("all", index=nuts3.index)
    return nuts3.str[: n[unit]]


def sector_code(nace4, unit):
    if unit == "none":
        return pd.Series("all", index=nace4.index)
    div = nace4.str[:2].astype(int)
    if unit == "division":
        return div.astype(str).str.zfill(2)
    table = NACE_SECTIONS if unit == "section" else NACE_A38
    return div.map(lambda d: division_to(table, d))


def term_values(df, term):
    if ":" in term:
        a, b = term.split(":")
        return df[a] * df[b]
    return df[term]


def design(df, terms, S):
    X = pd.DataFrame({"const": 1.0}, index=df.index)
    for t in terms:
        X[t] = term_values(df, t)
    sec = sector_code(df["nace4"], S["SECTOR_FE"])
    reg = region_code(df["nuts3"], S["REGION_FE"])
    if S["SECTOR_FE"] != "none":
        X = X.join(pd.get_dummies(sec, prefix="sec", drop_first=True, dtype=float))
    if S["REGION_FE"] != "none":
        X = X.join(pd.get_dummies(reg, prefix="reg", drop_first=True, dtype=float))
    return X


def sandwich(X, y, p, kind):
    w = p * (1 - p)
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    u = y - p
    if kind == "HC3":
        h = np.einsum("ij,jk,ik->i", X * w[:, None], bread, X)
        u = u / (1 - h)
    meat = X.T @ (X * (u ** 2)[:, None])
    V = bread @ meat @ bread
    if kind == "HC1":
        n, k = X.shape
        V = V * n / (n - k)
    elif kind not in ("HC0", "HC3"):
        raise ValueError(kind)
    return V


def fit_logit(df, terms, S):
    import statsmodels.api as sm
    X = design(df, terms, S)
    y = df[OUTCOME].astype(float).values
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sm.GLM(y, X.values, family=sm.families.Binomial()).fit(maxiter=S["MAX_ITER"])
    p = res.fittedvalues if hasattr(res.fittedvalues, "shape") else np.asarray(res.fittedvalues)
    V = sandwich(X.values, y, np.asarray(p), S["ROBUST_SE"])
    se = np.sqrt(np.diag(V))
    coef = pd.Series(res.params, index=X.columns)
    se = pd.Series(se, index=X.columns)
    ll, ll0, k = res.llf, res.llnull, X.shape[1]
    fit = {"N": len(y), "k": k, "LL": ll, "AIC": -2 * ll + 2 * k, "pseudoR2": 1 - ll / ll0,
           "LL0": ll0, "share_outcome": y.mean(), "converged": bool(res.converged),
           "warnings": "; ".join(sorted({str(c.category.__name__) for c in caught}))}
    ame = {}
    pp = np.asarray(p)
    for t in terms:
        if t in AME_TERMS:
            ame[t] = float(np.mean(coef[t] * pp * (1 - pp)))
    return coef, se, fit, ame


def sample_for(df, col, S):
    base = df[df["links_count"] > 0] if S["REQUIRE_LINK"] else df
    if S["COMMON_SAMPLE"]:
        common = sorted({v for c in COLUMNS if c not in (11, 13) for t in COLUMNS[c] for v in t.split(":")})
        base = base.dropna(subset=common + [OUTCOME])
    need = sorted({v for t in COLUMNS[col] for v in t.split(":")})
    return base.dropna(subset=need + [OUTCOME])


def estimate_all(df, S, columns=None):
    rows, fits, ames = [], [], []
    for col in (columns or COLUMNS):
        d = sample_for(df, col, S)
        coef, se, fit, ame = fit_logit(d, COLUMNS[col], S)
        for t in ["const"] + COLUMNS[col]:
            rows.append({"column": col, "term": t, "coef": coef[t], "se": se[t], "z": coef[t] / se[t]})
        fit["column"] = col
        fits.append(fit)
        for t, v in ame.items():
            ames.append({"column": col, "term": t, "ame": v})
    return pd.DataFrame(rows), pd.DataFrame(fits), pd.DataFrame(ames)
