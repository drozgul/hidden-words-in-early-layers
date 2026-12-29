"""
Checks that the plans, prompts, notebooks and programs that were frozen before each run are unchanged: compares their SHA-256 with the lists that were written at that time.
  python check_fingerprints.py
"""
import glob, hashlib, os, re, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ok = later = absent = 0; wrong = []
for f in sorted(glob.glob(os.path.join(ROOT, "paper", "*SHA-256*.txt"))):
    rows = re.findall(r"^([0-9a-f]{64})  (.+)$", open(f, encoding="utf8").read(), re.M); print("\n" + os.path.basename(f))
    for h, n in rows:
        p = os.path.normpath(os.path.join(ROOT, "paper", n))
        if not os.path.exists(p): absent += 1; print(f"   not in this repository   {n}")
        elif sha(p) == h: ok += 1; print(f"   unchanged                {n}")
        elif "SHA-256 of the frozen files" in f and "colab.ipynb" in n: later += 1; print(f"   changed by an amendment  {n}   (see the list after the amendment)")
        else: wrong.append(n); print(f"   DIFFERENT                {n}")
if not ok + later + absent + len(wrong): sys.exit("ERROR: no list with SHA-256 fingerprints was found in the folder paper. Nothing was checked.")
print(f"\n{ok} files unchanged, {later} changed by a documented amendment, {absent} not in this repository, {len(wrong)} different"); sys.exit(bool(wrong))
