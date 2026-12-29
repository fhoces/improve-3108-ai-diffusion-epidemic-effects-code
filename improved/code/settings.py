"""Every open choice of the build, as a named switch, with its place in the paper.

Paper: Dahlke, Beck, Kinne, Lenz, Dehghan, Woerter and Ebersberger (2024), "Epidemic effects in the
diffusion of emerging digital technologies: evidence from artificial intelligence adoption",
Research Policy 53(2), 104917. "S." pages are pages of the journal's supplementary material.

A run can change any switch with a JSON file: python3 code/run_all.py <inputs> <out> --settings my.json
"""

SETTINGS = {
    # Step 1. Paragraph class (section 3.1.1; S. p.4). The authors' classifier is not published:
    # its probability of "deep AI knowledge" per keyword paragraph is read from the inputs.
    "DEEP_THRESHOLD": 0.5,          # deep when p_deep >= threshold (class with the larger probability)

    # Step 2. Firm flags (section 3.1.1, 3.2.2.1): deepAI = 1 if at least one paragraph is deep (printed).
    "FIRM_RULE": "any",             # "any" (printed); kept as a switch for tests only

    # Step 3. Mimetic pressure, Eq. 2 (section 3.2.2.2).
    "REGION_UNIT": "nuts3",         # printed: NUTS3
    "SECTOR_DIGITS": 3,             # printed: NACE 3-digit
    "MIM_ADOPTER": "deep",          # "deep" (text, sections 3.1 and 3.2.2.1) or "any" (note of Fig. 2)
    "MIM_LEAVE_ONE_OUT": True,      # printed (Eq. 2 subtracts the focal firm)
    "SINGLETON_RATE": 0.0,          # value for a firm alone in its cell (not stated; Table 3 has no blanks)

    # Step 4. Links (section 3.2.2.3).
    "DROP_SELF_LINKS": True,        # not stated
    "DEDUPE_LINKS": True,           # not stated: one directed edge per ordered pair
    "LINK_COUNTING": "directed",    # "directed" (in + out edges; Table 3 maxima of the rec shares, 0.50) or "neighbours"
    "SUP_EXCLUDES_DEEP": False,     # Table 1 defines supAI on its own

    # Step 5. Cognitive proximity, Eq. 4 (section 3.2.2.4).
    "COGN_FORM": "similarity",      # "similarity" (text: cosine similarity, higher = closer) or "eq4_distance" (Eq. 4 as printed)
    "COGN_NORMALISE": "clip",       # "clip" to [0, 1], "minmax" over firms, or "none"

    # Step 6. Geographic proximity (section 3.2.2.4).
    "GEO_NORMALISE": "firm_minmax", # "firm_minmax" (mean km, inverted min-max over firms) or "pair_max"

    # Step 7. Networks (section 3.2.2.5; Tables 2 and 3).
    "AI_NETWORK_RULE": "edge_touches_ai",   # an edge with at least one AI-positive end
    "DEGREE_NORMALISE": "max",      # "max" (Table 3: maximum 1.00) or "n_minus_1"
    "BETWEENNESS_NORMALISE": "max", # "max" or "networkx" (pair count)
    "BETWEENNESS_K": None,          # None = exact; an integer = sampled sources (speed only)
    "CLOSENESS_NORMALISE": "minmax",# "minmax" (Table 3: 0.00 to 1.00) or "none"

    # Step 8. Controls (Table 1).
    "REFERENCE_YEAR": 2022,         # scraping in the first quarter of 2022 (section 3.1.1)
    "URBAN_POP": 50000,             # printed

    # Step 9. Sample (section 3; Table 4).
    "REQUIRE_LINK": True,           # firms with at least one within-sample link (380,805 in the paper)
    "COMMON_SAMPLE": True,          # one sample for columns 1 to 10 and 12 (all print the same N)

    # Step 10. Estimator (Eq. 1; Table 4 note).
    "SECTOR_FE": "a38",             # not stated: "section", "a38", "division", "none"
    "REGION_FE": "nuts1",           # not stated: "country", "nuts1", "nuts2", "nuts3", "none"
    "ROBUST_SE": "HC0",             # "HC0", "HC1", "HC3" (Table 4 note: "Robust standard errors")
    "MAX_ITER": 100,
}

# Step 11. The variable set of each column of Table 4 (names only; values are never typed here).
MAIN = ["cogn_mean", "geo_mean", "lnsize", "lnage", "InnoProb", "urban_d"]
MIM = ["AI_sec", "AI_reg"]
LINK = ["supAIshare", "deepAIshare"]
COLUMNS = {
    1: [],
    2: MAIN,
    3: MIM + MAIN,
    4: MIM + LINK + MAIN,
    5: MIM + LINK + MAIN + ["deepAIshare:cogn_mean"],
    6: MIM + LINK + MAIN + ["deepAIshare:geo_mean"],
    7: MIM + LINK + MAIN + ["AI_reg:deepAIshare"],
    8: MIM + LINK + MAIN + ["AI_sec:deepAIshare"],
    9: MIM + ["supAIrecshare", "deepAIrecshare"] + MAIN,
    10: MIM + LINK + MAIN + ["degree_ai"],
    11: MIM + LINK + MAIN + ["close_all"],
    12: MIM + LINK + MAIN + ["betw_all"],
    13: MIM + LINK + MAIN + ["degree_ai", "close_all"],
}
OUTCOME = "deepAI"
AME_TERMS = ["AI_sec", "AI_reg", "supAIshare", "deepAIshare", "supAIrecshare", "deepAIrecshare",
             "degree_ai", "close_all", "betw_all"]

# Public classifications (Eurostat NACE Rev.2): division ranges of each section and of each A*38 group.
NACE_SECTIONS = [("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39), ("F", 41, 43),
                 ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 63), ("K", 64, 66), ("L", 68, 68),
                 ("M", 69, 75), ("N", 77, 82), ("O", 84, 84), ("P", 85, 85), ("Q", 86, 88), ("R", 90, 93),
                 ("S", 94, 96), ("T", 97, 98), ("U", 99, 99)]
NACE_A38 = [("A", 1, 3), ("B", 5, 9), ("CA", 10, 12), ("CB", 13, 15), ("CC", 16, 18), ("CD", 19, 19),
            ("CE", 20, 20), ("CF", 21, 21), ("CG", 22, 23), ("CH", 24, 25), ("CI", 26, 26), ("CJ", 27, 27),
            ("CK", 28, 28), ("CL", 29, 30), ("CM", 31, 33), ("D", 35, 35), ("E", 36, 39), ("F", 41, 43),
            ("G", 45, 47), ("H", 49, 53), ("I", 55, 56), ("JA", 58, 60), ("JB", 61, 61), ("JC", 62, 63),
            ("K", 64, 66), ("L", 68, 68), ("MA", 69, 71), ("MB", 72, 72), ("MC", 73, 75), ("N", 77, 82),
            ("O", 84, 84), ("P", 85, 85), ("QA", 86, 86), ("QB", 87, 88), ("R", 90, 93), ("S", 94, 96),
            ("T", 97, 98), ("U", 99, 99)]

# Where each choice sits in the paper (written to out/choices.tsv).
PLACES = {
    "DEEP_THRESHOLD": "section 3.1.1; supplement p.4 (logistic regression head; threshold not stated)",
    "FIRM_RULE": "section 3.1.1 (at least one deep paragraph; printed)",
    "REGION_UNIT": "section 3.2.2.2 (NUTS3; printed)",
    "SECTOR_DIGITS": "section 3.2.2.2 (NACE 3-digit; printed)",
    "MIM_ADOPTER": "sections 3.1 and 3.2.2.2 (adopter = deep) against the note of Fig. 2 (AI-positive)",
    "MIM_LEAVE_ONE_OUT": "Eq. 2 (printed)",
    "SINGLETON_RATE": "not stated; Table 3 has 1,140,494 values",
    "DROP_SELF_LINKS": "section 3.2.2.3 (not stated)",
    "DEDUPE_LINKS": "section 3.2.2.3 (not stated)",
    "LINK_COUNTING": "section 3.2.2.3; Table 3 maxima (0.50 for rec shares)",
    "SUP_EXCLUDES_DEEP": "Table 1; note of Fig. A.2",
    "COGN_FORM": "section 3.2.2.4: text (cosine similarity) against Eq. 4 (1 minus cosine)",
    "COGN_NORMALISE": "section 3.2.2.4 (normalized to (0;1)); Table 3 range 0.00 to 0.95",
    "GEO_NORMALISE": "section 3.2.2.4 (inverted, normalized); Table 3 range 0.00 to 1.00",
    "AI_NETWORK_RULE": "section 3.2.2.5 (sub-graph filtering)",
    "DEGREE_NORMALISE": "Table 1 (normalized 0 to 1); Table 3 maximum 1.00",
    "BETWEENNESS_NORMALISE": "Table 1 (normalized 0 to 1); Table 3 maximum 1.00",
    "BETWEENNESS_K": "not in the paper (speed only)",
    "CLOSENESS_NORMALISE": "section 3.2.2.5 (largest component); Table 3 range 0.00 to 1.00",
    "REFERENCE_YEAR": "Table 1 (current year minus founding year); section 3.1.1 (2022)",
    "URBAN_POP": "Table 1 (population >= 50,000; printed)",
    "REQUIRE_LINK": "section 3 (380,805 firms with links)",
    "COMMON_SAMPLE": "Table 4 (same N in columns 1 to 10 and 12)",
    "SECTOR_FE": "Eq. 1 and Table 4 (Sector: Yes; level not stated; AIC implies 60 dummies with region)",
    "REGION_FE": "Eq. 1 and Table 4 (Region: Yes; level not stated)",
    "ROBUST_SE": "Table 4 note (robust standard errors; type not stated)",
    "MAX_ITER": "not in the paper",
}
