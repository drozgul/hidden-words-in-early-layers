"""
Paper 1, run 5.10: after the download. Copies the zip into results/run 5.10, compares the SHA-256 that Colab printed, unpacks, checks the word map (7B: the same 10 nearest words as on the Mac) and starts the frozen analysis.
Run it with:  <python> -I scripts/p1_run510_after_download.py 7B|13B|7B-R "<zip in Downloads>" <sha256 from Colab> ["<cache with near10-all.npz>"]
"""
import hashlib, json, os, shutil, subprocess, sys, zipfile
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); what, src, want = sys.argv[1:4]; size = what.split("-")[0]; R = os.path.join(P1, "results", "run 5.10", what); os.makedirs(R, exist_ok=True)
dst = os.path.join(R, os.path.basename(src)); os.path.exists(dst) or shutil.copy2(src, dst); have = hashlib.sha256(open(dst, "rb").read()).hexdigest(); assert have == want.strip(), f"the file is damaged: {have}"; print("SHA-256 as in Colab:", have[:16])
with zipfile.ZipFile(dst) as z: assert all(os.path.basename(n) == n for n in z.namelist()), z.namelist(); z.extractall(R)
info = json.load(open(os.path.join(R, next(f for f in os.listdir(R) if f.endswith("info.json"))))); print({k: v for k, v in info.items() if k in ("model", "gpu", "started", "finished", "finished_R", "plan_sha256", "sentences")}); print("checks:", {k: (v if not isinstance(v, list) else v[::6]) for k, v in info["checks"].items()})
frozen = {l.split("  ", 1)[1].strip(): l.split()[0] for l in open(os.path.join(P1, "Run 5.10 - SHA-256 after amendment 1.txt"), encoding="utf8") if "  " in l and len(l.split()[0]) == 64}
for f in ("scripts/p1_run510_analyze.py", "data/p1-run510-all.json", "Run 5.10 - test plan (frozen).md"): assert hashlib.sha256(open(os.path.join(P1, f), "rb").read()).hexdigest() == frozen[f], f"{f} was changed after the freeze"
assert info["plan_sha256"] == frozen["Run 5.10 - test plan (frozen).md"]; print("plan, prompts and analysis program are the frozen ones")
if what == "7B-R":                                                       # both readings together, only for the R-lens analysis
    a = dict(np.load(os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz"))); a.update(np.load(os.path.join(R, "p1-run510-7B-Rlens.npz")).items()); np.savez(os.path.join(R, "p1-run510-7B.npz"), **a)
else:
    a = np.load(os.path.join(R, f"p1-run510-{size}.npz")); print({k: a[k].shape for k in ("name", "top", "place", "near20", "map_words")})
    if size == "7B" and len(sys.argv) > 4: m = np.load(os.path.join(sys.argv[4], "near10-all.npz"))["NN"]; q = a["map_words"]; same = np.mean([len(set(m[k].tolist()) & set(a["near20"][k, :10].tolist())) / 10 for k in q[::7]]); print(f"word map: {100 * same:.2f}% of the 10 nearest words are the same as on the Mac")
r = subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", "p1_run510_analyze.py"), size, R, *(["R"] if what == "7B-R" else [])], capture_output=True, text=True); print(r.stdout[:9000] if r.returncode == 0 else r.stderr[-2500:])
