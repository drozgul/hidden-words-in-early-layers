"""
Downloads the large files from the release "data-v1" of this repository, puts them into the right folders and checks their SHA-256.
  python get_data.py           six files with the saved readouts (605 MB): enough to repeat all analyses
  python get_data.py lenses    the two J-lenses (3.1 GB), only needed to read the models again
Files that are already there and correct are not downloaded again. While the repository is private, the GitHub program "gh" is used (you must be signed in).
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, urllib.request
ROOT = os.path.dirname(os.path.abspath(__file__)); REPO, TAG = "drozgul/hidden-words-in-early-layers", "data-v1"; FILES = json.load(open(os.path.join(ROOT, "large-files.json"), encoding="utf8"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    return h.hexdigest()
bad = 0; lenses = sys.argv[1:] == ["lenses"]
for name, x in FILES.items():
    if x.get("lens", False) != lenses: continue
    goal = os.path.join(ROOT, x["path"])
    if os.path.exists(goal) and sha(goal) == x["sha256"]: print(f"already there and correct: {name}"); continue
    print(f"downloading {name} ({x['bytes'] / 1e6:.0f} MB) ...", flush=True); tmp = tempfile.mkdtemp(); new = os.path.join(tmp, name)
    try: urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/{TAG}/{name}", new)
    except Exception as e:
        if not shutil.which("gh") or subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", name, "-D", tmp]).returncode: print(f"  not possible: {e}"); bad += 1; continue
    if sha(new) != x["sha256"]: print("  the SHA-256 is different; the file is not used"); bad += 1; continue
    os.makedirs(os.path.dirname(goal), exist_ok=True); shutil.move(new, goal); print("  correct")
sys.exit(bool(bad))
