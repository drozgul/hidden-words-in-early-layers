"""Paper 1, run 5.14: tests the Colab program on the Mac with a TINY random OLMo-2 model.

The program file runs as in Colab (float32). Then some conditions are calculated again by hand: one
prompt at a time, in double precision, without hooks, batches and cache, with separate formulas.

Run it with:  <python> -I scripts/p1_test_run514_cpu.py 7B|13B "<scratch folder>"
"""
import copy
import json
import os
import sys
import time

import numpy as np

SIZE, OUT = sys.argv[1], os.path.join(sys.argv[2], "run514-" + sys.argv[1])
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)
WIDTH, BLOCKS = 32, {"7B": 32, "13B": 40}[SIZE]
os.environ.update(P1_BASE=OUT, P1_LIMIT="10", P1_PAIRS="2", HF_HUB_OFFLINE="1")
os.environ["P1_LENS_" + SIZE] = os.path.join(OUT, "tiny-lens.npy")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM  # noqa: E402

torch.manual_seed(7)
torch.set_num_threads(4)
config = Olmo2Config(vocab_size=100352, hidden_size=WIDTH, intermediate_size=64,
                     num_hidden_layers=BLOCKS, num_attention_heads=4, num_key_value_heads=4,
                     max_position_embeddings=256, pad_token_id=100277, eos_token_id=100265,
                     tie_word_embeddings=False)
tiny = Olmo2ForCausalLM(config).float().eval()
with torch.no_grad():
    for p in tiny.parameters():
        if p.dim() == 2:
            p.normal_(0, 0.25)
AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: tiny)
lens = np.random.default_rng(1).normal(size=(BLOCKS - 1, WIDTH, WIDTH)) * 0.3 + np.eye(WIDTH)
np.save(os.path.join(OUT, "tiny-lens.npy"), lens.astype(np.float16))

g = {"__name__": "__main__"}
source = open(os.path.join(P1, "p1_run514_program.py"), encoding="utf8").read()
exec(compile(source, "p1_run514_program.py", "exec"), g)
t0 = time.time()
g["run_model"](SIZE)
g["save_all"]()
print(f"program finished after {time.time() - t0:.0f} s")

# ------------------------------------------------------------------ by hand, in double precision
INPUTS, J = g["INPUTS"], np.load(os.path.join(OUT, "tiny-lens.npy")).astype(np.float64)
model = copy.deepcopy(tiny).double()
U = model.lm_head.weight[:100278].detach().numpy()
G = model.model.norm.weight.detach().numpy()
EPS = model.model.norm.variance_epsilon


def direction(token, layer):
    v = J[layer].T @ (G * U[token])
    return v / np.sqrt(v @ v)


def forward(ids, change):
    """States of layers 0 ... N - 2 after the change, and the scores after the last token."""
    n = len(ids)
    mask = torch.triu(torch.full((n, n), float("-inf"), dtype=torch.float64), 1)[None, None]
    position = torch.arange(n)[None]
    with torch.no_grad():
        x = model.model.embed_tokens(torch.tensor([ids]))
        rope = model.model.rotary_emb(x, position)
        states = []
        for layer in range(BLOCKS + 1):
            if layer <= BLOCKS - 2:
                x = torch.tensor(change(layer, x[0].numpy().copy()))[None]
                states.append(x[0].numpy().copy())
            if layer < BLOCKS:
                out = model.model.layers[layer](x, attention_mask=mask, position_ids=position,
                                                position_embeddings=rope)
                x = out[0] if isinstance(out, tuple) else out
        y = model.model.norm(x)[0, -1].numpy()
    return states, U @ y


def lens_place(state, layer, word):
    y = J[layer] @ state
    s = U @ (y / np.sqrt((y ** 2).mean() + EPS) * G)
    return 1 + int((s > s[INPUTS["words"][word]].max()).sum())


def tokens_of(kind, cue, n):
    if kind == "all":
        return list(range(1, n))
    if kind == "before the cue":
        return [t for t in range(cue[0] - len(cue), cue[0]) if t >= 3]
    return cue


def by_hand(row, own, other, control, ids, cue, clean, partner, column, noise, written=()):
    """States and scores of one condition; the change is a function of the layer and the states.
    written = tokens that the model has already written after the prompt."""
    if row["kind"] == "clean":
        return forward(ids + list(written), lambda layer, h: h)

    def change(layer, h):
        if not row["first"] <= layer <= row["last"]:
            return h
        if row["kind"] == "whole":
            for k, t in enumerate(cue):
                h[t] = partner[layer][max(len(partner[layer]) - len(cue) + k, 0)]
            return h
        a, b = direction(own["hidden_token"], layer), direction(other["hidden_token"], layer)
        V = np.stack([a, b], 1)
        for t in tokens_of(row["tokens"], cue, len(ids)):
            source = cue[-1] if row["kind"] == "place" else t   # "place": the move of the end of the cue
            before = np.linalg.solve(V.T @ V, V.T @ clean[layer][source])
            if row["kind"] == "full":                        # both values are set to the exchanged values
                now = np.linalg.solve(V.T @ V, V.T @ h[t])
                h[t] = h[t] + V @ (before + row["dose"] * (before[::-1] - before) - now)
                continue
            d = V @ (before[::-1] - before)                   # the planned move at dose 1
            sign, size = np.sign(d @ (b - a)), np.sqrt(d @ d)
            if row["kind"] in ("without", "only"):
                tokens = own["answer_tokens"][column] + other["answer_tokens"][column]
                A = np.stack([direction(k, layer) for k in tokens], 1)
                part = A @ np.linalg.lstsq(A, d, rcond=None)[0]
                d = part if row["kind"] == "only" else d - part
            elif row["kind"] == "control":
                w = [next(f["hidden_token"] for f in INPUTS["facts"].values() if f["hidden"] == c.lower())
                     for c in control]
                q = direction(w[1], layer) - direction(w[0], layer)
                d = sign * size * q / np.sqrt(q @ q)
            elif row["kind"] == "logit":
                u = [G * U[k] / np.sqrt(((G * U[k]) ** 2).sum()) for k in (own["hidden_token"],
                                                                            other["hidden_token"])]
                d = sign * size * (u[1] - u[0]) / np.sqrt(((u[1] - u[0]) ** 2).sum())
            elif row["kind"] == "random":
                d = size * noise
            d = row["dose"] * d
            length = np.sqrt(d @ d)
            already = (h[t] - clean[layer][t]) @ d / length
            h[t] = h[t] + (length - already) * d / length
        return h
    return forward(ids + list(written), change)


bad = checked = eight = 0
done = set()
largest = 0.0
rng = np.random.default_rng(3)
prompts = {(p["fact"], p["prompt"]): p for p in INPUTS["prompts"]}
for column, prompt in enumerate(("first", "second")):
    z = np.load(os.path.join(OUT, "run5.14", f"p1-run514-{SIZE}-exchange-{prompt}.npz"))
    rows = g["conditions"](SIZE, prompt)
    assert z["kind"].tolist() == [r["kind"] for r in rows]
    kinds = sorted(set(z["kind"].tolist()))
    for n, pair in enumerate(INPUTS["pairs"][SIZE][:2]):
        own, other = INPUTS["facts"][pair["fact"]], INPUTS["facts"][pair["partner"]]
        mine, theirs = prompts[pair["fact"], prompt], prompts[pair["partner"], prompt]
        ids, cue = [100257] + mine["ids"], [k + 1 for k in mine["cue"]]
        clean, _ = forward(ids, lambda layer, h: h)
        partner_states, _ = forward([100257] + theirs["ids"], lambda layer, h: h)
        partner = [s[[k + 1 for k in theirs["cue"]]] for s in partner_states]
        noise = np.random.default_rng([514, n, column]).normal(size=WIDTH)
        noise /= np.sqrt(noise @ noise)
        chosen = [int(rng.choice(np.flatnonzero(z["kind"] == k))) for k in kinds]
        chosen += [int(i) for i in rng.choice(len(rows), 8, replace=False)]
        for i in chosen:
            states, scores = by_hand(rows[i], own, other, pair["control"], ids, cue, clean, partner, column,
                                     noise)
            top = scores.max()
            log = scores - top - np.log(np.exp(scores - top).sum())
            wanted = [np.log(np.exp(log[a["answer_tokens"][column]]).sum()) for a in (own, other)]
            error = float(np.abs(np.array(wanted) - z["chance"][n, i]).max())
            largest = max(largest, error)
            same = int(scores.argmax()) == int(z["tokens"][n, i, 0])
            fine = error < 2e-2 and same
            where = np.flatnonzero(z["measured"] == i)
            if len(where):
                for layer in (0, 6, BLOCKS - 2):
                    for k, t in enumerate((cue[-1], len(ids) - 1)):
                        for w, word in enumerate((own["hidden"], other["hidden"])):
                            a, b = lens_place(states[layer][t], layer, word), z["place"][n, where[0], layer, k, w]
                            fine &= abs(a - int(b)) <= max(2, 0.003 * a)
                far = np.sqrt(((states[6][cue[-1]] - clean[6][cue[-1]]) ** 2).sum())
                fine &= abs(far - z["moved"][n, where[0], 6]) < 1e-2 * max(1, far)
            if len(done) < 9 and rows[i]["kind"] not in done:     # all eight written tokens, once per kind
                done.add(rows[i]["kind"])
                written = []
                for _ in range(8):
                    _, s = by_hand(rows[i], own, other, pair["control"], ids, cue, clean, partner, column, noise,
                                   written)
                    written.append(int(s.argmax()))
                fine &= written == z["tokens"][n, i].tolist()
                eight += 1
            checked += 1
            bad += not fine
            if not fine:
                print("DIFFERENT:", prompt, n, i, rows[i], "error", round(error, 4), "same token", same)
# ------------------------------------------------------------------ parts 1 and 2: places and first words
for name, key in (("cue", "prompts"), ("anthropic", "anthropic")):
    z = np.load(os.path.join(OUT, "run5.14", f"p1-run514-{SIZE}-{name}.npz"))
    words = [str(w) for w in z["words"]]
    for i in rng.choice(10, 4, replace=False):
        states, scores = forward([100257] + INPUTS[key][i]["ids"], lambda layer, h: h)
        rows = np.arange(z["first_row"][i], z["first_row"][i + 1])
        for r in rng.choice(rows, 2):
            for layer in (0, 9, BLOCKS - 2):
                state = states[layer][1 + z["token"][r]]
                y = J[layer] @ state
                s = U @ (y / np.sqrt((y ** 2).mean() + EPS) * G)
                bad += len(set(np.argsort(-s)[:10].tolist()) ^ set(z["top"][layer, r].tolist())) > 2
                for k in rng.choice(np.flatnonzero(z["pair_row"] == r), 3):
                    a, b = lens_place(state, layer, words[z["pair_word"][k]]), int(z["place"][layer, k])
                    bad += abs(a - b) > max(2, 0.003 * a)
                    checked += 1
        bad += int(np.argmax(scores)) != int(z["answer"][i, 0])
        last = rows[-1]
        if z["token"][last] == len(INPUTS[key][i]["ids"]) - 1:
            bad += int(np.argmax(scores)) != int(z["following"][last, 0])
print(f"{eight} completions of eight tokens calculated by hand")
print(f"{SIZE}: {checked} conditions and places calculated by hand, {bad} different, largest difference of the "
      f"log-probabilities {largest:.1e}:", "ALL TESTS PASSED" if not bad else "FAILED")
for name in sorted(os.listdir(os.path.join(OUT, "run5.14"))):
    print("  ", name, round(os.path.getsize(os.path.join(OUT, "run5.14", name)) / 1e6, 2), "MB")
