# Identifying Hidden Words in Early Layers

Code, data, plans and interactive pages for the paper by **Mustafa Ozgul, M.D.** (A1 Diagnosis, Irvine, California, USA).
Paper: *link follows (arXiv)*

## The question

A language model completes "The capital city of the country where Vasco da Gama was born is" with "Lisbon". The word in between, **Portugal**, stays hidden. We call Vasco da Gama the *cue*, Portugal the *hidden word* and Lisbon the *answer*. The Jacobian lens (J-lens; Gurnee et al., 2026) translates the internal states of a model into words. Its readouts in the early layers have been described as noisy. We left the lens unchanged, read it at every token, and asked whether it shows hidden words in the early layers.

## Main results

Two open models: OLMo-2-1124-7B-Instruct (220 new prompts) and OLMo-2-1124-13B-Instruct (433 prompts). "Shown" means: among the first ten words of the J-lens. In parentheses: control words, which are the hidden words of other prompts from the same topic.

| | 7B | 13B |
|---|---|---|
| Hidden word shown at the cue, all layers before the workspace (sensory layers: 0 to 21 of 32, and 0 to 24 of 40) | 87.3% (4.9%) | 87.1% (7.7%) |
| The same in the first half of the layers | 76.4% (4.0%) | 82.2% (5.8%) |
| The same in the first third of the layers | 63.6% (2.2%) | 57.5% (2.3%) |
| Found without knowing it: among the first ten words of a simple ranking of the words at the cue | 75.9% (1.5%) | 74.6% (1.5%) |
| At the cue, when the question does not need the hidden word (sensory layers) | 84.5% | 81.5% |
| At the last token: needed / not needed (second half of the layers) | 93.6% / 44.5% | 89.6% / 39.5% |

A word that can be read is no proof that the model uses it.

## Interactive pages

The folder `docs` contains four pages. Download them and open them in a browser; they work without the internet.

- `table-s1.html`: all 677 facts, and in which layers the hidden word was shown
- `before-and-after-the-cue.html`: read a prompt together with the model, token by token
- `words-from-0-to-100.html`: related words at every token, scored by two language models
- `the-sky-of-one-prompt.html`: the hidden word (Sun), its planets and moons, layer by layer, in 3D

## Repeat the analysis (no GPU needed)

```
pip install -r requirements.txt
python get_data.py             # six large files with the saved readouts (605 MB); checks their SHA-256
python check_fingerprints.py   # are the plans and programs still the versions that were frozen before the runs?
python reproduce.py main       # repeats the main results and compares every number (a few minutes)
python reproduce.py            # repeats all analyses
```

One program can also be started alone, for example `cd paper` and `python -I scripts/p1_sensory_numbers.py`. The first lines of every program say what it does and which file it writes. Some programs read the result files of others; `reproduce.py` starts them in the right order. A few programs were frozen before a run and contain a private folder of the author; `run_frozen.py` starts them without a change of the file.

## Read the models again (GPU needed)

The notebooks `paper/p1_run510_7B_colab.ipynb`, `p1_run510_13B_colab.ipynb`, `p1_run512_colab.ipynb` and `p1_run513_colab.ipynb` were run on Google Colab (A100 with 40 GB; transformers 5.24.1, torch 2.14.1). All prompts are inside the notebooks. The analysis was made with Python 3.12.0.

| Model | Version on Hugging Face |
|---|---|
| allenai/OLMo-2-1124-7B-Instruct | `470b1fba1ae01581f270116362ee4aa1b97f4c84` |
| allenai/OLMo-2-1124-13B-Instruct | `3a5c85baefbb1896a54d56fe2e76c0395627ddf4` |

The notebooks need the average Jacobian (the J-lens) of the model. The J-lens of the 7B model is calculated by `first-experiment/make_the_lens_7B.py` (64 texts, about 75 minutes), and the J-lens of the 13B model by its notebook (32 texts, about 80 minutes). Both are also in the release: `python get_data.py lenses` (3.1 GB).

## Folders

| Folder | Content |
|---|---|
| `paper/` | plans (frozen before each run, with SHA-256), notebooks, programs (`scripts`), prompts (`data`), saved results (`results`) and the numbers of the paper as JSON files (`figures/p1-*.json`) |
| `first-experiment/` | prompts, notebook, programs and results of the first experiment (330 facts, 7B model) |
| `figures/` | the figures of the paper and of the supplement |
| `tables/` | Table S1, the complete list of the 677 facts, as an Excel file |
| `docs/` | the four interactive pages |

`Exp #5 - J-lens tool` is only a link to `first-experiment`, because the frozen programs use the old folder name. (Windows: if the link does not work, make a copy of `first-experiment` with this name.)

**Which file belongs to which part of the paper?** The files are in `paper/figures`, if no other folder is named.

| Part of the paper | File | Program (`paper/scripts`) |
|---|---|---|
| Table 5 (planned tests 1 to 6) | `results/run 5.10/*/p1-run510-*-tests.json` | `p1_run510_analyze.py`, repeated by `p1_run510_second_calculation.py` |
| Table 5 (tests 7 to 10) | `results/run 5.10/*/p1-run510-*-amendment2.json` | `p1_run510_amendment2.py` |
| Table 6, Table S24, Figure S5 (groups of layers) | `results/run 5.12/p1-run512-analysis.json` | `p1_run512_analyze.py` |
| Tables 7 and 8, Figures 2 to 4 | `p1-sensory-numbers.json` | `p1_sensory_numbers.py` |
| Tables S4, S5, S7, S10, S17, S21 and S23, Figure 6 | `p1-sensory-checks-*.json` | `p1_sensory_checks.py` |
| Tables S15 (first experiment) | `first-experiment/results/run 5.9/exp5-run5.9-tests.json` | `first-experiment/scripts/exp5_run59_analyze.py` |
| Tables S19, S20 and S22, Figure S4 (scores from 0 to 100) | `p1-related-0-100.json` | `p1_related_0_100_analyze.py` |
| Tables S27 and S28, Figure S6 (wider search, tests 11 to 13) | `p1-run513-analysis.json`, `p1-run513-sensory.json` | `p1_run513_analyze.py`, `p1_run513_sensory.py` |
| Tables S29 and S30 (other borders, depth, all facts) | `p1-after-review.json` | `p1_after_review.py` |
| Table S31 (search without knowing the hidden word) | `p1-rank-at-cue.json` | `p1_rank_at_cue.py`, repeated by `p1_rank_at_cue_check.py` |
| Section 12 (same planet rule for control words), section 16 (tests 6 and 9 with other rules) | `p1-planet-rule-check.json`, `p1-control-rule-checks.json` | `p1_planet_rule_check.py`, `p1_control_rule_checks.py` |

## Words in the older files

The plans and programs were written while the study was running, and some names changed later.

| In the older files | In the paper |
|---|---|
| name | cue |
| Sun, target word | hidden word |
| own prompt, twin, named twin | first, second and third prompt |
| early | first half of the layers (plan of run 5.10) |
| run 5.9 | first experiment |
| run 5.10 | second experiment |
| run 5.12 | groups of layers |
| run 5.13; its tests 1a, 1b, 2 and 3 | wider search; tests 11a, 11b, 12 and 13 |
| "half" in `p1-sensory-checks-*.json` | sensory layers (the program reuses older programs with another range) |
| investigator | author |
| CV chat, reviewer | a second session of Claude that checked the work |

## The saved readouts

`p1-run510-7B.npz` and `p1-run510-13B.npz` contain, for every prompt, token and layer, the first 40 words of the J-lens (`top`, as numbers of `forms`) and the exact place of the hidden word (`place`). `offsets` gives the first token of every prompt, `cond` the kind of the prompt (0 = needs the hidden word, 1 = does not need it, 2 = third prompt), and `ok` says whether the model completed it correctly. `near20` contains the 20 nearest words on the word map. `p1-run513-*.npz` contain the exact places of the hidden words, the answers and the control words.

## Use of artificial intelligence

The author proposed the questions, decided on the experiments and stated predictions before the runs. The programs and the prompts were written by Claude Opus 5.6 (Anthropic) under the direction of the author, and other models checked them. The paper describes this in detail.

## License

Code: MIT License (`LICENSE`). Prompts, results, figures, plans and pages: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tokenizer of OLMo 2 is from the Allen Institute for AI (Apache License 2.0). The token numbers of the web texts come from C4 (ODC-BY; Raffel et al., 2020).

## Citation

See `CITATION.cff`. The arXiv number will be added.
