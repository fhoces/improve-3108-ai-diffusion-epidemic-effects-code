"""Planted errors: each is put into a copy of code/, the chain runs on the made-up files, and test_all.py
must FAIL. python3 test/plant_errors.py <code folder> <made-up inputs> <report file>

Runs use a sampled betweenness (BETWEENNESS_K = 150) and columns 3, 4 and 10, for speed only.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

PLANTS = [
    ("Eq. 2 without subtracting the focal firm", "pipeline.py",
     "num, den = a - flag, n - 1", "num, den = a, n"),
    ("links merged on a wrong key (target id shifted by one row)", "pipeline.py",
     "    return e.reset_index(drop=True), n_unknown",
     "    e = e.assign(target_bvd_id=np.roll(e[\"target_bvd_id\"].values, 1))\n"
     "    e = e[e[\"source_bvd_id\"] != e[\"target_bvd_id\"]]\n"
     "    return e.reset_index(drop=True), n_unknown"),
    ("deepAIshare divided by AI links instead of all links", "pipeline.py",
     "        out[name] = np.where(tot > 0, num / tot.replace(0, 1), 0.0)",
     "        ai_tot = out[\"bvd_id\"].map(g[\"deep_w\"] + g[\"sup_w\"]).fillna(0)\n"
     "        out[name] = np.where(ai_tot > 0, num / ai_tot.replace(0, 1), 0.0)"),
    ("firm flag from most paragraphs instead of at least one", "pipeline.py",
     "        deep = g[\"deep\"].max()", "        deep = (g[\"deep\"].mean() > 0.5).astype(int)"),
    ("region dummies at NUTS3, the unit of AI_reg", "settings.py",
     "\"REGION_FE\": \"nuts1\"", "\"REGION_FE\": \"nuts3\""),
    # added at the second check: before the closeness test of test_all.py, no check failed for this error
    ("closeness on the whole network instead of its largest component", "pipeline.py",
     "    C = G.subgraph(comp)", "    C = G"),
]


def main():
    code_dir, inputs, report = sys.argv[1:4]
    env = dict(os.environ)
    lines = []
    all_caught = True
    for name, fname, old, new in PLANTS:
        tmp = tempfile.mkdtemp()
        cdir = os.path.join(tmp, "code")
        shutil.copytree(code_dir, cdir, ignore=shutil.ignore_patterns("__pycache__"))
        path = os.path.join(cdir, fname)
        src = open(path).read()
        if src.count(old) != 1:
            raise SystemExit("plant not applied: " + name)
        open(path, "w").write(src.replace(old, new))
        sfile = os.path.join(tmp, "speed.json")
        json.dump({"BETWEENNESS_K": 150}, open(sfile, "w"))
        run = os.path.join(tmp, "out")
        r1 = subprocess.run([sys.executable, os.path.join(cdir, "run_all.py"), inputs, run, "--settings", sfile,
                             "--columns", "3,4,10"], capture_output=True, text=True, env=env)
        if r1.returncode != 0:
            caught, why = True, "the chain stopped: " + r1.stderr.strip().splitlines()[-1][:120]
        else:
            r2 = subprocess.run([sys.executable, os.path.join(HERE, "test_all.py"), cdir, inputs, run],
                                capture_output=True, text=True, env=env)
            fails = [x for x in r2.stdout.splitlines() if x.startswith("FAIL")]
            caught = r2.returncode != 0
            why = "%d checks failed, first: %s" % (len(fails), fails[0].split("\t")[1] if fails else "none")
        all_caught &= caught
        lines.append("%s\tplanted: %s\t%s" % ("PASS (caught)" if caught else "FAIL (not caught)", name, why))
        print(lines[-1])
        shutil.rmtree(tmp)
    open(report, "w").write("\n".join(lines) + "\n")
    sys.exit(0 if all_caught else 1)


if __name__ == "__main__":
    main()
