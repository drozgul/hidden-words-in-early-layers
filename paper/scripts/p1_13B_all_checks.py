"""
Paper 1: everything that follows the frozen analysis of the 13B, one program after the other (8 GB of memory: never at the same time). Every output is printed in short form.
Run it with:  <python> -I scripts/p1_13B_all_checks.py [first step] [last step]        steps: 1 the four tests of amendment 2, 2 second calculation, 3 cut-offs, 4 planet then Sun, 5 wrong answers, 6 last token, 7 order of the steps, 8 neighbors of the prompt words, 9 new hidden words only, 10 landmark, 11 planet then Sun a second time, 12 figures
"""
import os, subprocess, sys, time
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run = os.path.join(P1, "results", "run 5.10", "13B"); a, b = (int(v) for v in (sys.argv[1:3] + ["1", "12"][len(sys.argv) - 1:]))
S = [("p1_run510_amendment2.py", ["13B", run]), ("p1_run510_second_calculation.py", ["13B", run]), *((f"p1_{n}.py", [run, "run510-13B"]) for n in ("robust_cutoffs", "planet_then_sun", "wrong_answers", "last_token_controls", "order_of_steps", "extra_checks", "new_hidden_words", "landmark")), ("p1_planet_then_sun_second.py", ["13B", run]), ("p1_figures_v4.py", [])]
for k in range(a, b + 1):
    f, arg = S[k - 1]; t = time.time(); r = subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", f), *arg], capture_output=True, text=True, env={**os.environ, "P1_MODEL": "13B"}); print(f"=== {k} {f}: {'ok' if r.returncode == 0 else 'ERROR'}, {time.time() - t:.0f} s"); print("\n".join(l[:210] for l in (r.stdout if r.returncode == 0 else r.stderr[-1500:]).splitlines()[:14]))
