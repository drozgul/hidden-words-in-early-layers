"""Reviewer program (Fable, code review). (a) Which tokens count as a word form? Found from the saved lists (top_token against top) and the embedded table of the notebook.
(b) The texts for the average Jacobian (embedded in the notebooks): shape, start token, overlap of the 13B texts with the 7B texts.     Run:  python -I f06_forms_and_corpus.py"""
import base64, gzip, io, json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
def embedded(nb, key):
    src = "".join(json.load(open(os.path.join(P1, nb), encoding="utf8"))["cells"][2]["source"]); m = re.search(r'"%s": gzip\.decompress\(base64\.b64decode\("([^"]+)"\)\)' % key, src); return gzip.decompress(base64.b64decode(m.group(1)))
W = np.load(io.BytesIO(embedded("p1_run510_13B_colab.ipynb", "WORDS"))); forms, lut = W["forms"].astype(str), W["lut"]; print("forms", len(forms), "| tokens", len(lut), "| tokens with a form", int((lut >= 0).sum()))
dec = [tk.decode([t]) for t in range(len(lut))]; has = lut >= 0
rule = lambda s: re.sub(r"[^a-z]", "", s.strip().lower())
ok_same = sum(1 for t in np.flatnonzero(has) if forms[lut[t]] == dec[t].strip().lower()); print("tokens whose form is the token itself, lower case, spaces removed:", ok_same, "of", int(has.sum()))
alpha = np.array([d.strip().isalpha() and d.strip().isascii() for d in dec]); print("tokens that consist only of letters a-z (after strip):", int(alpha.sum()), "| of these without a form:", int((alpha & ~has).sum()), "| tokens with a form that are not pure letters:", int((has & ~alpha).sum()))
print("  examples, pure letters but no form:", [dec[t] for t in np.flatnonzero(alpha & ~has)[:25]]); print("  examples, form but not pure letters:", [(dec[t], forms[lut[t]]) for t in np.flatnonzero(has & ~alpha)[:25]])
ln = np.array([len(f) for f in forms]); print("length of the forms: min", ln.min(), "| forms with 1, 2, 3 letters:", [int((ln == k).sum()) for k in (1, 2, 3)])
sp = np.array([d[:1] == " " for d in dec]); wd = np.unique(lut[has & sp]); print("forms with at least one token that begins with a space (= words on the map):", len(wd), "| shortest:", min(len(forms[k]) for k in wd))
no_space = np.setdiff1d(np.arange(len(forms)), wd); print("forms not on the map:", len(no_space), "examples:", forms[no_space[:30]].tolist())
ntok = np.bincount(lut[has], minlength=len(forms)); print("tokens per form: mean %.2f, max %d (%s)" % (ntok.mean(), ntok.max(), forms[ntok.argmax()]))
facts = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]; hid = sorted({re.sub(r"[^a-z]", "", x["hidden"].lower()) for x in facts}); at = {f: i for i, f in enumerate(forms)}; print("hidden words:", len(hid), "| not a form:", [h for h in hid if h not in at], "| not on the map:", [h for h in hid if h in at and at[h] not in set(wd.tolist())])
for nb, key in (("p1_run510_13B_colab.ipynb", "CORPUS"), ("p1_run510_7B_colab.ipynb", "CORPUS")):
    c = np.load(io.BytesIO(embedded(nb, key)))["ids"]; print(nb, "texts:", c.shape, c.dtype, "| first token of the texts:", np.unique(c[:, 0])[:5], "| start token 100257 anywhere:", bool((c == 100257).any()), "| first text begins:", repr(tk.decode(c[0, :12].tolist())))
    if "13B" in nb: c13 = c
    else: print("   the 13B texts are the first 32 of the 7B texts:", bool((c[:32] == c13).all()))
