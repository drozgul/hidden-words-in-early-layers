"""Paper 1, run 5.14 (Colab, one A100): the cue alone, Anthropic's prompts, Portugal becomes Spain.

Part 1  reads the cue without a question, and both prompts after a long neutral opening.
Part 2  reads Anthropic's 93 two-step prompts at every token.
Part 3  exchanges the hidden word at the cue and lets the model complete the prompt.
No result is printed. Everything is saved in one zip file and analysed on the Mac.

Layer l = the state after l blocks (0 = the token embedding). The J-lens reads layers 0 to N - 2.
Token positions in the inputs do not count the start token; "+ 1" below adds it.
"""
import gc
import hashlib
import json
import os
import time
import zipfile

import numpy as np
import torch

MODELS = {"7B": dict(name="allenai/OLMo-2-1124-7B-Instruct", blocks=32,
                     third=10, sensory=21, workspace=28,    # last layer of each range
                     revision="470b1fba1ae01581f270116362ee4aa1b97f4c84"),
          "13B": dict(name="allenai/OLMo-2-1124-13B-Instruct", blocks=40,
                      third=12, sensory=24, workspace=32,
                      revision="3a5c85baefbb1896a54d56fe2e76c0395627ddf4")}
START, VOCABULARY = 100257, 100278
DOSES = (0.5, 1.0, 2.0, 4.0)
NEW_TOKENS = 8
BASE = os.environ.get("P1_BASE", "/content/P1")
LIMIT = int(os.environ.get("P1_LIMIT", "0")) or None        # only for tests on the Mac
PAIRS = int(os.environ.get("P1_PAIRS", "0")) or None        # only for tests on the Mac
TEST = "P1_BASE" in os.environ
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RUN = os.path.join(BASE, "run5.14")
INFO = {"run": "5.14", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "models": {}, "checks": {}}


# ------------------------------------------------------------------ the model and its lens

def load(size: str):
    """The model, its last norm, its output layer and the J-lens: [layers, d, d] on the GPU."""
    from transformers import AutoModelForCausalLM
    plan = MODELS[size]
    dtype = torch.float32 if DEVICE == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(plan["name"], revision=plan["revision"],
                                                 device_map=DEVICE, dtype=dtype)
    model.eval()
    model.requires_grad_(False)
    assert model.config.num_hidden_layers == plan["blocks"] and not model.config.tie_word_embeddings
    assert model.dtype == dtype, model.dtype
    file, digest, size_in_bytes = LENS[size]
    path = os.environ.get("P1_LENS_" + size, "/content/" + file)
    if not TEST:
        assert os.path.getsize(path) == size_in_bytes, f"{file} is not complete"
        found = hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
        assert found == digest, f"{file} is damaged"
    lens = torch.from_numpy(np.load(path)).to(DEVICE)
    gain = model.model.norm.weight.float()
    unembedding = model.lm_head.weight[:VOCABULARY].float()
    eps = float(model.model.norm.variance_epsilon)
    return model, lens, gain, unembedding, eps


def clean_states(model, ids: torch.Tensor):
    """States of all lens layers [layers, prompts, tokens, d] and the scores of the next word."""
    out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    return torch.stack(out.hidden_states[:-2]), out.logits[..., :VOCABULARY]


def complete(model, ids: torch.Tensor, edit=None):
    """The next 8 tokens (always the most likely one) and the first scores: [n, 8], [n, V].

    edit(layer, states) may change the states while the model reads the prompt.
    """
    hooks = []
    if edit is not None:
        def hook_for(layer):
            def hook(module, arguments, output):
                if isinstance(output, tuple):
                    return (edit(layer, output[0]),) + output[1:]
                return edit(layer, output)
            return hook
        modules = [model.model.embed_tokens] + list(model.model.layers[:-2])
        hooks = [m.register_forward_hook(hook_for(layer)) for layer, m in enumerate(modules)]
    try:
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    first = out.logits[:, -1, :VOCABULARY].float()
    tokens = [first.argmax(-1)]
    for _ in range(NEW_TOKENS - 1):
        out = model(input_ids=tokens[-1][:, None], past_key_values=out.past_key_values,
                    use_cache=True, logits_to_keep=1)
        tokens.append(out.logits[:, -1, :VOCABULARY].float().argmax(-1))
    return torch.stack(tokens, 1), first


def word_table(words: list[str]) -> torch.Tensor:
    """Tokens of every word [words, forms]; short rows are filled up with their first token."""
    lists = [INPUTS["words"][w] for w in words]
    width = max(map(len, lists))
    return torch.tensor([t + [t[0]] * (width - len(t)) for t in lists], device=DEVICE)


# ------------------------------------------------------------------ parts 1 and 2: reading

def read_prompts(prompts, model, lens, gain, unembedding, eps, batch: int = 32) -> dict:
    """Places of words in the list of the J-lens at chosen tokens, for all layers.

    prompts: list of dict(ids, tokens = positions to read, words = words to look up).
    """
    names = sorted({w for p in prompts for w in p["words"]})
    number = {w: k for k, w in enumerate(names)}
    table = word_table(names)
    first_row = np.cumsum([0] + [len(p["tokens"]) for p in prompts])
    layers = lens.shape[0]
    kept = torch.zeros((layers, int(first_row[-1]), lens.shape[1]), dtype=model.dtype)
    following = np.zeros((int(first_row[-1]), 40), np.int32)
    answers = np.zeros((len(prompts), NEW_TOKENS), np.int32)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["ids"]))
    groups = []
    for i in order:                                         # groups of prompts with the same length
        if groups and len(groups[-1]) < batch and (len(prompts[groups[-1][0]]["ids"])
                                                   == len(prompts[i]["ids"])):
            groups[-1].append(i)
        else:
            groups.append([i])
    for group in groups:
        ids = torch.tensor([[START] + prompts[i]["ids"] for i in group], device=DEVICE)
        states, scores = clean_states(model, ids)
        done, _ = complete(model, ids)
        for k, i in enumerate(group):
            rows = slice(int(first_row[i]), int(first_row[i + 1]))
            at = torch.tensor(prompts[i]["tokens"], device=DEVICE) + 1
            kept[:, rows] = states[:, k, at].cpu()
            following[rows] = scores[k, at].float().topk(40).indices.cpu().numpy()
            answers[i] = done[k].cpu().numpy()
    pair_row = np.concatenate([np.repeat(np.arange(first_row[i], first_row[i + 1]), len(p["words"]))
                               for i, p in enumerate(prompts)])
    pair_word = np.concatenate([np.tile([number[w] for w in p["words"]], len(p["tokens"]))
                                for p in prompts])
    found = np.zeros((layers, len(pair_row)), np.uint32)
    top = np.zeros((layers, int(first_row[-1]), 10), np.int32)
    for layer in range(layers):
        jacobian = lens[layer].float()
        for a in range(0, int(first_row[-1]), 256):
            scores = read(kept[layer, a:a + 256].to(DEVICE).float(), jacobian, gain, unembedding, eps)
            top[layer, a:a + 256] = scores.topk(10).indices.cpu().numpy()
            mine = np.flatnonzero((pair_row >= a) & (pair_row < a + 256))
            every = places(scores, table).cpu().numpy()
            found[layer, mine] = every[pair_row[mine] - a, pair_word[mine]]
    return dict(first_row=first_row, token=np.concatenate([p["tokens"] for p in prompts]),
                words=np.array(names), pair_row=pair_row.astype(np.uint32),
                pair_word=pair_word.astype(np.uint16), place=found, top=top,
                following=following, answer=answers)


def reading(size, *parts) -> None:
    """Parts 1 and 2: read all prompts and save the places."""
    facts, topics = INPUTS["facts"], {}
    for f in facts.values():
        topics.setdefault(f["topic"], set()).add(f["hidden"])
    prompts = []
    for p in INPUTS["prompts"][:LIMIT]:
        f = facts[p["fact"]]
        tokens = sorted({*p["cue"], len(p["ids"]) - 1})
        words = sorted(topics[f["topic"]] | set(f["answer_words"]))
        prompts.append(dict(ids=p["ids"], tokens=tokens, words=words))
    result = read_prompts(prompts, *parts)
    chosen = INPUTS["prompts"][:LIMIT]
    np.savez_compressed(f"{RUN}/p1-run514-{size}-cue.npz", fact=np.array([p["fact"] for p in chosen]),
                        prompt=np.array([p["prompt"] for p in chosen]), **result)
    items = INPUTS["anthropic"][:LIMIT]
    every = sorted({w for x in items for w in x["words"]})
    prompts = [dict(ids=x["ids"], tokens=list(range(len(x["ids"]))), words=every) for x in items]
    result = read_prompts(prompts, *parts)
    np.savez_compressed(f"{RUN}/p1-run514-{size}-anthropic.npz",
                        name=np.array([x["name"] for x in items]), **result)


# ------------------------------------------------------------------ part 3: the exchange

def conditions(size: str, prompt: str) -> list[dict]:
    """All conditions of one prompt; number 0 is the untouched run.

    kind   full     the exchange itself (Portugal becomes Spain)
           without  the same move without the directions of the answers
           only     only the directions of the answers in this move
           control  two other words with the same question, a move of the same length
           random   a random direction, a move of the same length
           logit    the directions of the logit lens, a move of the same length
           place    the move of the last token of the cue, but at the tokens directly before the cue
           whole    the complete state of the cue comes from the prompt of the partner
    first, last     layers in which the states are changed
    like            the condition "full" with the same layers and dose
In every layer of the block, the states are held at the planned distance from the untouched run.
    """
    plan = MODELS[size]
    last_lens_layer = plan["blocks"] - 2
    rows = [dict(kind="clean", first=0, last=-1, dose=0.0, tokens="cue", like=0)]

    def add(kind, first, last, dose, tokens="cue", like=0):
        rows.append(dict(kind=kind, first=first, last=last, dose=dose, tokens=tokens, like=like))
        return len(rows) - 1

    first_prompt = prompt == "first"
    split = ("without", "only", "control", "random", "logit") if first_prompt else ("without", "control",
                                                                                     "random")
    for last in (plan["sensory"], plan["third"]):
        for dose in DOSES:
            full = add("full", 0, last, dose)
            for kind in split:
                add(kind, 0, last, dose, like=full)
            if first_prompt:
                add("place", 0, last, dose, tokens="before the cue", like=full)
        add("whole", 0, last, 1.0)
    for dose in (1.0, 2.0):
        add("full", 0, last_lens_layer, dose, tokens="all")
        add("full", 0, plan["sensory"], dose, tokens="all")
        for tokens in ("all", "cue"):                       # Gurnee et al.: all tokens, workspace layers
            full = add("full", plan["sensory"] + 1, plan["workspace"], dose, tokens=tokens)
            add("control", plan["sensory"] + 1, plan["workspace"], dose, tokens=tokens, like=full)
        for layer in range(last_lens_layer + 1):            # layer by layer
            full = add("full", layer, layer, dose)
            add("control", layer, layer, dose, like=full)
        if first_prompt:
            for layer in range(1, plan["sensory"]):         # from each layer on
                full = add("full", layer, plan["sensory"], dose)
                add("control", layer, plan["sensory"], dose, like=full)
    return rows


def portions(rows: list[dict], limit: int = 110) -> list[list[int]]:
    """Splits the conditions into batches (memory). Every batch begins with the untouched run (0), and a
    condition stays together with the condition "full" that it is made from."""
    groups = [[i] + [k for k, q in enumerate(rows) if q["like"] == i and k != i]
              for i, r in enumerate(rows) if r["kind"] in ("full", "whole")]
    result = [[0]]
    for group in groups:
        if len(result[-1]) + len(group) > limit:
            result.append([0])
        result[-1] += group
    return result


class Exchange:
    """Changes the states of all conditions of one prompt, layer by layer (one row = one condition)."""

    def __init__(self, rows, length, cue, pair, answers, control, logit, random, partner,
                 measured, reference):
        """rows       the conditions, number 0 is the untouched run
        cue        positions of the cue, start token counted
        pair       directions of the hidden word and of the partner's word [layers, 2, d]
        answers    directions of all accepted answers of both facts [layers, k, d]
        control    directions of two other words [layers, 2, d]
        logit      the same pair for the logit lens [2, d];  random: one random direction [d]
        partner    untouched states at the cue of the partner's prompt [layers, tokens, d]
        measured   conditions whose states are kept for the lens
        reference  the condition whose change is measured (all sensory layers, dose 1), or None
        """
        self.rows, self.pair, self.answers, self.control = rows, pair, answers, control
        self.logit, self.random, self.cue = logit, random, cue
        before = [t for t in range(cue[0] - len(cue), cue[0]) if t >= 3]
        places_of = {"cue": cue, "before the cue": before, "all": list(range(1, length))}
        self.mask = torch.zeros((len(rows), length, 1), device=DEVICE)
        for i, r in enumerate(rows):
            self.mask[i, places_of[r["tokens"]]] = 1.0
        self.dose = torch.tensor([r["dose"] for r in rows], device=DEVICE)
        shared = partner.shape[1]                           # both cues are aligned at their last token
        source = [max(shared - len(cue) + k, 0) for k in range(len(cue))]
        self.partner = partner[:, source]
        self.measured, self.reference = measured, reference
        self.kept, self.size = [], []

    def __call__(self, layer: int, h: torch.Tensor) -> torch.Tensor:
        active = [i for i, r in enumerate(self.rows) if r["first"] <= layer <= r["last"]]
        clean = h[0].float()
        if active:
            h = h.clone()
            vectors = self.pair[layer]
            shift = planned_shift(clean, vectors)               # the move of the exchange at dose 1
            sign = torch.sign(shift @ (vectors[1] - vectors[0]))[:, None]
            without, only = split_by_answers(shift, self.answers[layer])
            control, logit = self.control[layer], self.logit
            shifts = {"without": without, "only": only, "random": same_length(shift, self.random),
                      "control": sign * same_length(shift, control[1] - control[0]),
                      "logit": sign * same_length(shift, logit[1] - logit[0]),
                      "place": shift[self.cue[-1]].expand_as(shift)}
            for kind in ("full", *shifts):
                mine = [i for i in active if self.rows[i]["kind"] == kind]
                if not mine:
                    continue
                now, dose = h[mine].float(), self.dose[mine]
                if kind == "full":
                    change = exchange(now, clean, vectors, dose)
                else:
                    change = hold(now, clean, dose[:, None, None] * shifts[kind])
                h[mine] = (now + change * self.mask[mine]).to(h.dtype)
            for i in active:
                if self.rows[i]["kind"] == "whole":
                    h[i, self.cue] = self.partner[layer].to(h.dtype)
            if self.reference in active:                    # how large is the planned move at the cue?
                at = self.cue[-1]
                self.size.append([float(shift[at].norm()), float(clean[at].norm())])
        self.kept.append(h[self.measured][:, [self.cue[-1], h.shape[1] - 1]])
        return h


def exchange_all(size, model, lens, gain, unembedding, eps) -> None:
    """Part 3: every pair of facts, first and second prompt, all conditions in one batch."""
    prompts = {(p["fact"], p["prompt"]): p for p in INPUTS["prompts"]}
    facts, pairs = INPUTS["facts"], INPUTS["pairs"][size][:PAIRS]
    control_token = {f["hidden"]: f["hidden_token"] for f in facts.values()}
    layers = lens.shape[0]
    for prompt in ("first", "second"):
        rows = conditions(size, prompt)
        measured = [i for i, r in enumerate(rows) if r["kind"] in ("clean", "full", "whole")
                    or (r["kind"] in ("control", "without") and r["first"] == 0 and r["last"] > 0)]
        line = {i: k for k, i in enumerate(measured)}
        reference = next(i for i, r in enumerate(rows) if r["kind"] == "full" and r["dose"] == 1.0)
        batches = portions(rows)
        assert sorted({i for part in batches for i in part}) == list(range(len(rows)))
        tokens = np.zeros((len(pairs), len(rows), NEW_TOKENS), np.int32)
        chance = np.zeros((len(pairs), len(rows), 2), np.float32)
        place = np.zeros((len(pairs), len(measured), layers, 2, 2), np.uint32)
        moved = np.zeros((len(pairs), len(measured), layers), np.float32)
        length = np.zeros((len(pairs), layers, 2), np.float32)
        started = time.time()
        for n, pair in enumerate(pairs):
            own, other = facts[pair["fact"]], facts[pair["partner"]]
            mine, theirs = prompts[pair["fact"], prompt], prompts[pair["partner"], prompt]
            column = 0 if prompt == "first" else 1
            answers = [own["answer_tokens"][column], other["answer_tokens"][column]]
            wanted = torch.tensor([own["hidden_token"], other["hidden_token"],
                                   *[control_token[w.lower()] for w in pair["control"]],
                                   *answers[0], *answers[1]], device=DEVICE)
            directions = torch.stack([word_vectors(wanted, lens[k].float(), gain, unembedding)
                                      for k in range(layers)])
            logit = unembedding[wanted[:2]] * gain
            noise = np.random.default_rng([514, n, column]).normal(size=lens.shape[1])
            random = torch.tensor(noise / np.linalg.norm(noise), device=DEVICE, dtype=torch.float32)
            other_ids = torch.tensor([[START] + theirs["ids"]], device=DEVICE)
            partner = clean_states(model, other_ids)[0][:, 0, [k + 1 for k in theirs["cue"]]]
            position = [k + 1 for k in mine["cue"]]
            table = word_table([own["hidden"], other["hidden"]])
            for part in batches:
                some = [dict(rows[i], like=part.index(rows[i]["like"])) for i in part]
                ids = torch.tensor([[START] + mine["ids"]], device=DEVICE).expand(len(some), -1)
                inside = [k for k, i in enumerate(part) if i in line]
                edit = Exchange(some, ids.shape[1], position, directions[:, :2], directions[:, 4:],
                                directions[:, 2:4], logit / logit.norm(dim=-1, keepdim=True), random,
                                partner, inside, part.index(reference) if reference in part else None)
                written, scores = complete(model, ids, edit)
                tokens[n, part] = written.cpu().numpy()
                log = scores.log_softmax(-1)
                chance[n, part] = torch.stack([log[:, a].logsumexp(-1) for a in answers], 1).cpu().numpy()
                target = [line[part[k]] for k in inside]
                for k in range(layers):
                    states = edit.kept[k].float()            # [conditions, end of the cue + last token, d]
                    moved[n, target, k] = (states[:, 0] - states[0, 0]).norm(dim=-1).cpu().numpy()
                    scores = read(states.flatten(0, 1), lens[k].float(), gain, unembedding, eps)
                    best = scores[:, table].amax(-1)
                    where = 1 + torch.stack([(scores > best[:, w:w + 1]).sum(-1) for w in (0, 1)], 1)
                    place[n, target, k] = where.reshape(len(inside), 2, 2).cpu().numpy()
                if edit.size:
                    length[n, :len(edit.size)] = edit.size
            if n % 40 == 0:
                print(f"  {size}, {prompt} prompt: {n} of {len(pairs)}, {time.time() - started:.0f} s",
                      flush=True)
        np.savez_compressed(
            f"{RUN}/p1-run514-{size}-exchange-{prompt}.npz", fact=np.array([p["fact"] for p in pairs]),
            partner=np.array([p["partner"] for p in pairs]), tokens=tokens, chance=chance, place=place,
            length=length, moved=moved, measured=np.array(measured), kind=np.array([r["kind"] for r in rows]),
            first=np.array([r["first"] for r in rows]), last=np.array([r["last"] for r in rows]),
            dose=np.array([r["dose"] for r in rows]), where=np.array([r["tokens"] for r in rows]),
            like=np.array([r["like"] for r in rows]))


# ------------------------------------------------------------------ everything for one model

def run_model(size: str) -> None:
    started = time.time()
    os.makedirs(RUN, exist_ok=True)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    parts = load(size)
    print(f"{size}: loaded in {time.time() - started:.0f} s", flush=True)
    with torch.no_grad():
        reading(size, *parts)
        print(f"{size}: parts 1 and 2 finished after {time.time() - started:.0f} s", flush=True)
        exchange_all(size, *parts)
    memory = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0
    INFO["models"][size] = dict(seconds=round(time.time() - started), gpu_memory_gb=round(memory, 1))
    print(size, "finished:", INFO["models"][size], flush=True)
    del parts
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def save_all() -> str:
    """One zip file with all results; prints its fingerprint."""
    INFO["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    json.dump(INFO, open(f"{RUN}/p1-run514-info.json", "w"), indent=1)
    path = f"{BASE}/p1-run514-all.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(os.listdir(RUN)):
            z.write(os.path.join(RUN, name), name)
    digest = hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
    print(f"RUN 5.14 FINISHED | {os.path.getsize(path) / 1e6:.0f} MB | SHA-256 {digest}", flush=True)
    return path
