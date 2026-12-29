"""
Repeats the analyses of the paper from the saved readouts and compares every result with the file in this repository.
  python reproduce.py            all analyses (about 35 minutes on a laptop with 8 GB of memory; one program at a time)
  python reproduce.py main       only the main results (about 3 minutes)
  python reproduce.py exchange   only the third experiment, run 5.14 (about 12 minutes)
  python reproduce.py figures    only the figures
First run:  python get_data.py   (downloads the large readouts and checks their SHA-256)
A result counts as "same" if every number is equal. The files of the repository are restored after the comparison.
"""
import json, os, shutil, subprocess, sys, tempfile, time
ROOT = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(ROOT, "paper"); R = {m: os.path.join(P, "results", "run 5.10", m) for m in ("7B", "13B")}; FIRST = os.path.join(P, "results", "run 5.9 with the program of run 5.10"); B = ("7B", "13B"); what = sys.argv[1] if len(sys.argv) > 1 else "all"
def fig(n): return os.path.join("figures", n + ".json")
MAIN = [(["p1_run510_analyze.py", m, R[m]], [f"results/run 5.10/{m}/p1-run510-{m}-tests.json"]) for m in B] + [(["p1_run510_second_calculation.py", m, R[m]], []) for m in B] + [(["p1_run510_amendment2.py", m, R[m]], [f"results/run 5.10/{m}/p1-run510-{m}-amendment2.json"]) for m in B] + [(["p1_run512_analyze.py"], ["results/run 5.12/p1-run512-analysis.json"]), (["p1_layer_groups_summary.py"], [fig("p1-layer-groups")]), (["p1_layer_blocks.py"], [fig("p1-layer-groups")]), (["p1_run513_analyze.py"], [fig("p1-run513-analysis")]), (["p1_run513_sensory.py"], [fig("p1-run513-sensory")]), (["p1_sensory_numbers.py"], [fig("p1-sensory-numbers")]), (["p1_after_review.py"], [fig("p1-after-review")]), (["p1_rank_at_cue.py", "test"], [fig("p1-rank-at-cue")])]
MORE = [(["p1_sensory_checks.py", m, x], [fig(f"p1-sensory-checks-{m}-{x}")]) for m, xs in (("7B", "abcdefgh"), ("13B", "abcdef"), ("first", "bc")) for x in xs] + [(["p1_rank_at_cue_check.py"], []), (["p1_small_tables.py"], [fig("p1-small-tables")]), (["p1_planet_rule_check.py"], [fig("p1-planet-rule-check")]), (["p1_control_rule_checks.py"], [fig("p1-control-rule-checks")]), (["p1_related_0_100_analyze.py"], [fig("p1-related-0-100"), "results/words at the name 0 to 100/scores.json"])] + [([f"p1_{n}.py"], [fig(f)]) for n, f in (("sensory_last", "p1-sensory-last"), ("sensory_supplement", "p1-sensory-supplement"), ("sensory_sharpness", "p1-sensory-sharpness"), ("after_the_cue", "p1-after-the-cue"), ("position_curve", "p1-position-curve"), ("periphery_at_name", "p1-periphery-at-name"), ("layer_zero_all_names", "p1-layer-zero-all-names"), ("empty_lists", "p1-empty-lists"), ("first_three_layers", "p1-first-three-layers"), ("layer_before", "p1-layer-before"), ("related_kinds", "p1-related-kinds"), ("related_empty", "p1-related-empty"), ("last_token_or_every_token", "p1-last-token-or-every-token"), ("logit_lens_baseline", "p1-logit-lens-baseline"), ("layer_groups_shares", "p1-layer-groups-shares"), ("run513_check", "p1-run513-check"), ("order_interval", "p1-order-interval"))]
MORE += [([f"p1_{n}.py", m], [fig(f"{f}-{m}")]) for m in B for n, f in (("review_checks", "p1-review-checks"), ("review_checks_2", "p1-review-checks-2"), ("review_checks_3", "p1-review-checks-3"), ("three_rings", "p1-three-rings"), ("location", "p1-location"), ("empty_lists_all_layers", "p1-empty-lists-all-layers"), ("periphery", "p1-periphery"))] + [(["p1_reader_checks.py", m, R[m]], [fig(f"p1-reader-checks-run510-{m}")]) for m in B]
MORE += [(["p1_second_review_numbers.py", k], [fig(f"p1-second-review-{k}")]) for k in ("need", "agreement")] + [(["p1_direction_answer.py"], [fig("p1-direction-answer")])]          # Tables S34 to S36
EXCHANGE = [(["p1_run514_analyze.py"], [fig("p1-run514-analysis")]), (["p1_run514_more.py"], [fig("p1-run514-more")])] + [(["p1_run514_amendment" + k + ".py"], [fig("p1-run514-amendment" + k)]) for k in "34"] + [(["p1_run514_after_review.py"], [fig("p1-run514-after-review")]), (["p1_exchange_page_data.py"], [fig("p1-exchange-page")]), (["p1_exchange_page_test.py"], [])] + [(["p1_run514_second_corrected.py", k], []) for k in ("second", "amendment3", "amendment4")]          # Tables 10, 11 and S37 to S44
FIGS = [(["p1_figures_v10_sensory.py"], []), (["p1_figure3_v11.py"], []), (["p1_figure_region.py"], [fig("p1-region-by-layer")]), (["p1_figure_solar_system.py"], []), (["p1_figures_supp_sensory.py"], []), (["p1_figure_layer_groups.py"], []), (["p1_run514_figures.py"], [])]
def same(a, b):
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float): return a == b or (a != a and b != b) or (a is not None and b is not None and abs(a - b) <= 1e-9 * max(1, abs(a)))
    return a == b
def load(p, cmd):
    x = json.load(open(p, encoding="utf8"))
    if cmd[0] == "p1_layer_groups_summary.py": x = {k: {a: b for a, b in v.items() if a != "cka"} if isinstance(v, dict) else v for k, v in x.items()}          # this entry is added by the next program, p1_layer_blocks.py
    return x
need = [os.path.join(R[m], f"p1-run510-{m}.npz") for m in B] + [os.path.join(P, "results", "run 5.13", f"p1-run513-{m}.npz") for m in B] + [os.path.join(P, "results", "run 5.14", f"p1-run514-{m}-{k}.npz") for m in B for k in ("cue", "anthropic", "exchange-first", "exchange-second")]; gone = [os.path.relpath(f, ROOT) for f in need if not os.path.exists(f)]
if gone: sys.exit("The large files with the saved readouts are missing (" + ", ".join(gone) + ").\nRun this first:  python get_data.py")
good = wrong = 0
for cmd, files in {"main": MAIN, "exchange": EXCHANGE, "figures": FIGS}.get(what, MAIN + MORE + EXCHANGE + FIGS):
    keep = tempfile.mkdtemp(); old = {}; t = time.time()
    for f in files: shutil.copy2(os.path.join(P, f), os.path.join(keep, str(len(old)))); old[f] = os.path.join(keep, str(len(old)))
    env = dict(os.environ); frozen = "~/Library/Caches" in open(os.path.join(P, "scripts", cmd[0]), encoding="utf8").read(); start = [os.path.join(ROOT, "run_frozen.py"), cmd[0]] if frozen else [os.path.join("scripts", cmd[0])]          # programs with a private folder of the author: see run_frozen.py
    r = subprocess.run([sys.executable, "-I", *start, *cmd[1:]], cwd=P, capture_output=True, text=True, env=env); name = " ".join([cmd[0], *(os.path.basename(c) for c in cmd[1:])])
    if r.returncode: wrong += 1; print(f"FAILED     {name}: {(r.stderr.strip().splitlines() or ['?'])[-1][:200]}", flush=True)
    else:
        d = [f for f in files if not same(load(old[f], cmd), load(os.path.join(P, f), cmd))]; wrong += bool(d); good += not d; print(f"{'DIFFERENT ' if d else 'same      ' if files else 'ran       '} {name}  ({time.time() - t:.0f} s)" + (f"  {d}" if d else ""), flush=True)
    for f, k in old.items(): shutil.copy2(k, os.path.join(P, f))
print(f"\n{good} programs without a difference, {wrong} with a problem"); sys.exit(bool(wrong))
