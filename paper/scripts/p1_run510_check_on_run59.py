"""
Paper 1: does the analysis of run 5.10 give the known numbers when it gets the raw reading of run 5.9? (positive control, before the freeze)
Expected, from p1_check_token_pieces.py, p1_early_layers.py, p1_main_result.py and p1_planets_travel.py: 214 facts; itself 80.8% (6.0% control), either 89.3% (26.2%), first third either 78.0% (16.5%), test 4 +40.2, test 5 +3.3, test 6 +49.5 (n 130).
Run it with:  <python> -I scripts/p1_run510_check_on_run59.py "<scratch folder>" "<cache with near10-all.npz>"
"""
import importlib.util, json, os, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment"); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
sp = importlib.util.spec_from_file_location("an", os.path.join(P1, "scripts", "p1_run510_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an)
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")); w = np.load(os.path.join(E, "data", "exp5-run59-words.npz")); idx = np.flatnonzero(z["kind"] < 2); off = z["offsets"]; rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx]); near = np.load(os.path.join(sys.argv[2], "near10-all.npz"))["NN"]
np.savez(os.path.join(OUT, "p1-run510-7B.npz"), n_layers=32, name=z["name"][idx], cond=z["kind"][idx], offsets=np.cumsum([0] + [off[i + 1] - off[i] for i in idx]), ok=z["answer_ok"][idx], place=z["hid_place"][rows], top=w["lut"][z["top_lens"][rows]], token_ids=z["token_ids"][rows], forms=w["forms"], near20=np.concatenate([near, near], 1))
r = an.main("7B", OUT, os.path.join(P1, "data", "p1-run510-all.json"))["main"]; q = dict(n=r["n"], itself=r["half, itself"]["hidden"][0], itself_control=r["half, itself"]["control"][0], either=r["half, either"]["hidden"][0], either_control=r["half, either"]["control"][0], third=r["third, either"]["hidden"][0], third_control=r["third, either"]["control"][0], t4=r["tests"][3][0], t5=r["tests"][4][0], t6=r["tests"][5][0], n6=r["test 6"]["n"])
want = dict(n=214, itself=80.8, itself_control=6.0, either=89.3, either_control=26.2, third=78.0, third_control=16.5, t4=40.2, t5=3.3, t6=49.5, n6=130); print("\nTHE KNOWN NUMBERS COME BACK:", q == want, "" if q == want else {k: (q[k], want[k]) for k in q if q[k] != want[k]})
