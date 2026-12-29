"""
Starts one of the programs that were frozen before a run, without changing its file (its SHA-256 must stay the same).
Some of these programs read a file from a private folder on the computer of the author (~/Library/Caches/my-studies-tmp/p1). This start program replaces the folder in the memory, and the program then reads the same file from this repository.
  python run_frozen.py p1_run513_analyze.py [other words for the program]
"""
import os, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); PRIVATE = "~/Library/Caches/my-studies-tmp/p1"
NEW = {"on59b/p1-run510-7B.npz": "paper/results/run 5.9 with the program of run 5.10/p1-run510-7B.npz", "fc-key": "paper/results/cache/fc-key", "novelty3": "paper/results/cache"}
path = os.path.join(ROOT, "paper", "scripts", os.path.basename(sys.argv[1])); code = open(path, encoding="utf8").read()
for old, new in NEW.items(): code = code.replace(f"{PRIVATE}/{old}", os.path.join(ROOT, *new.split("/")).replace("\\", "/"))
assert PRIVATE not in code, "this program uses another private file"
sys.argv = [path, *sys.argv[2:]]; exec(compile(code, path, "exec"), {"__name__": "__main__", "__file__": path})
