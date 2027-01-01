# Hidden Words in Early Layers and a Sky of Words

Code, data, plans and interactive pages for the paper by **Mustafa Ozgul, M.D.** (A1 Diagnosis, Irvine, California, USA).
Paper: https://www.alphaxiv.org/abs/2612.hidden-words-in-early-layers (alphaXiv, DOI [10.83249/mqmj-hf74](https://doi.org/10.83249/mqmj-hf74); version 3, 31 December 2026; earlier titles: Identifying Hidden Words in Early Layers; Identifying Hidden Words in the Early Layers of LLMs: A Planetary Analogy)  
Web version with the supplement and the interactive pages: https://claude.ai/artifact/TMRwjKih44voZniWMCcsQn

## The result in three lines

1. A language model completes "The capital city of the country where Vasco da Gama was born is" with "Lisbon". **Portugal** stays hidden. The unchanged Jacobian lens (J-lens; Gurnee et al., 2026) shows this hidden word in the first third of the layers, if it is read at the *cue* (Vasco da Gama): in 63.6% (7B) and 57.5% (13B) of the prompts, and in 0 of 220 and 1 of 433 prompts at the last token.
2. At the cue, the word is shown almost as often when the question does not need it. At the last token, it is shown more than twice as often when the question needs it.
3. A word that is written into the cue can decide the answer. We exchanged the hidden word inside the model for another word, while the text stayed the same. For example, Italy became Pakistan at the cue *Vespa*, and the 7B model wrote Islamabad and not Rome. The answer followed the new word in 38.7% (7B) and 33.6% (13B) of the prompts, and in 76.6% and 66.4% with a move twice as large (after a control move: at most 2.4%). The first planned tests, with a weaker exchange or with fewer layers, were not passed. The exchange does not prove that the untouched model uses its own hidden word.

![The hidden word at the cue (left) and at the last token (right), layer by layer](figures/figure-4.png)

*Violet: the question needs the hidden word. Pink: it does not. Gray: control words. Left: at the cue. Right: at the last token.*

## If you have ten minutes, read these five files

| File | What it shows |
|---|---|
| [`paper/core/lens.py`](paper/core/lens.py) | how a state of the model is translated into words, and which direction belongs to a word |
| [`paper/core/interventions.py`](paper/core/interventions.py) | how one hidden word is exchanged for another (for example Italy for Pakistan) without a change of the text |
| [`paper/core/make_tables.py`](paper/core/make_tables.py) | how the main tables and figures are calculated from the saved places of the words |
| [`paper/core/tests/test_core.py`](paper/core/tests/test_core.py) | what we tested in these functions, with a very small model |
| [`paper/Run 5.14 - test plan.md`](paper/Run%205.14%20-%20test%20plan.md) | a complete plan, frozen before the run, with the pass mark of every test |

## Three commands (no GPU, no download of large files)

```
pip install -r requirements.txt
python paper/core/make_tables.py        # Tables 7 and 8, Figures 2 and 4 from 1.4 MB of data, in some seconds
python check_fingerprints.py            # are the plans and programs still the versions that were frozen before the runs?
```

## Main results

Two open models: OLMo-2-1124-7B-Instruct (220 new prompts) and OLMo-2-1124-13B-Instruct (433 prompts). "Shown" means: among the first ten words of the J-lens. In parentheses: control words, which are the hidden words of other prompts from the same topic.

| | 7B | 13B |
|---|---|---|
| Hidden word shown at the cue, first third of the layers (strictest check) | 63.6% (2.2%) | 57.5% (2.3%) |
| The same in the first half of the layers | 76.4% (4.0%) | 82.2% (5.8%) |
| The same in all layers before the workspace (sensory layers: the token embedding and layers 0 to 20 of 32, or 0 to 23 of 40) | 87.3% (4.9%) | 87.1% (7.7%) |
| Found without knowing it: among the first ten words of a simple ranking of the words at the cue | 75.9% (1.5%) | 74.6% (1.5%) |
| At the cue, when the question does not need the hidden word (sensory layers) | 84.5% | 81.5% |
| At the last token: needed / not needed (second half of the layers) | 93.6% / 44.5% | 89.6% / 39.5% |
| The cue alone, without any question (first third of the layers) | 65.5% | 57.7% |
| Exchange of the hidden word at the cue: answer of the new word, strength 1 / strength 2 | 38.7% / 76.6% | 33.6% / 66.4% |
| The same after a control move, strength 1 / strength 2 | 0.0% / 2.4% | 0.0% / 0.0% |

## How the layers are counted

Since version 3 of the paper, the layers are counted as in the code of Gurnee et al. (2026): **layer 0 is the state after the first block** of the model, and the state before it is the token embedding (E). Versions 1 and 2 of the paper called the token embedding layer 0, and all other numbers were higher by one. No result changed.

The plans, the programs and the data files are older and were frozen before the runs. In them, index 0 is the token embedding, and **index *l* is layer *l* − 1 of the paper**. For example, the range (0, 22) of the 7B model in `make_tables.py` means the token embedding and layers 0 to 20.

## Interactive pages

The folder `docs` contains five pages. Download them and open them in a browser; they work without the internet.

- `table-s1.html`: all 677 facts, and in which layers the hidden word was shown
- `before-and-after-the-cue.html`: read a prompt together with the model, token by token
- `words-from-0-to-100.html`: related words at every token, scored by two language models
- `the-sky-of-one-prompt.html`: the hidden word (Sun), its planets and moons, layer by layer, in 3D (six prompts; in the web version, 267 prompts)
- `change-the-hidden-word.html`: exchange the hidden word inside the model and see what it writes, for the pairs of both models (third experiment)

Questions about politicians, wars and political events are counted in all numbers, but the pages do not show them as examples. The complete list is in `table-s1.html`.

## Repeat all analyses (no GPU needed)

```
pip install -r requirements.txt
python get_data.py             # 14 files with the saved readouts (726 MB); checks their SHA-256
python check_fingerprints.py   # are the plans and programs still the versions that were frozen before the runs?
python reproduce.py main       # repeats the main results and compares every number (a few minutes)
python reproduce.py exchange   # repeats the third experiment: the exchange of the hidden word
python reproduce.py            # repeats all analyses
```

One program can also be started alone, for example `cd paper` and `python -I scripts/p1_sensory_numbers.py`. The first lines of every program say what it does and which file it writes. Some programs read the result files of others; `reproduce.py` starts them in the right order. A few programs were frozen before a run and contain a private folder of the author; `run_frozen.py` starts them without a change of the file.

## Read the models again (GPU needed)

The notebooks `paper/p1_run510_7B_colab.ipynb`, `p1_run510_13B_colab.ipynb`, `p1_run512_colab.ipynb`, `p1_run513_colab.ipynb` and `p1_run514_colab (…).ipynb` were run on Google Colab (A100 with 40 GB; run 5.14 with the 7B model: L4 with 24 GB; transformers 5.24.1, torch 2.14.1). On another computer: `pip install -r requirements-gpu.txt`. All prompts are inside the notebooks. The analysis was made with Python 3.12.0.

| Model | Version on Hugging Face |
|---|---|
| allenai/OLMo-2-1124-7B-Instruct | `470b1fba1ae01581f270116362ee4aa1b97f4c84` |
| allenai/OLMo-2-1124-13B-Instruct | `3a5c85baefbb1896a54d56fe2e76c0395627ddf4` |

The notebooks need the average Jacobian (the J-lens) of the model. The J-lens of the 7B model is calculated by `first-experiment/make_the_lens_7B.py` (64 texts, about 75 minutes), and the J-lens of the 13B model by its notebook (32 texts, about 80 minutes). Both are also in the release: `python get_data.py lenses` (3.1 GB).

## Folders

| Folder | Content |
|---|---|
| `paper/core/` | short, readable modules: the lens, the exchange of a word, the statistics, the main tables, and their tests. They give the same values as the frozen programs |
| `paper/core-data/` | the places of the hidden words and of the control words that the main tables need (1.4 MB) |
| `paper/` | plans (frozen before each run, with SHA-256), notebooks, programs (`scripts`), prompts (`data`), saved results (`results`) and the numbers of the paper as JSON files (`figures/p1-*.json`) |
| `first-experiment/` | prompts, notebook, programs and results of the first experiment (330 facts, 7B model) |
| `paper/web-and-pdf/` | programs for the web version and the PDF |
| `paper/earlier-versions/` | earlier versions of figures and pages; not used in the final paper |
| `independent-checks/` | programs that the two reviewing models (Claude Fable 5.2 and Claude Sonnet 5.6) wrote to repeat the calculations |
| `figures/` | the figures of the paper and of the supplement |
| `tables/` | Table S1, the complete list of the 677 facts, as an Excel file |
| `docs/` | the five interactive pages |

`Exp #5 - J-lens tool` is only a link to `first-experiment`, because the frozen programs use the old folder name. (Windows: if the link does not work, make a copy of `first-experiment` with this name.)

**Which program belongs to which part of the paper?** The programs are in `paper/scripts` and in `first-experiment`. Their results are the files `paper/figures/p1-*.json` and `paper/results`.

| Part of the paper | Programs |
|---|---|
| J-lens of the 7B model | `first-experiment/make_the_lens_7B.py`; web texts: `exp5_prepare_corpus.py` |
| J-lens of the 13B model, readouts, block of the attention | `p1_run510_13B_colab.ipynb` (7B: `p1_run510_7B_colab.ipynb`; first experiment: `exp5_run59_colab.ipynb`) |
| Prompts | `exp5_run59_make_sentences.py`, `p1_run510_make_sentences.py`, `p1_run510_build_all.py` |
| Check of all facts by three models | `p1_fact_check_lists.py`, `p1_fact_check_analyze.py`, `p1_fact_check_three.py` |
| Tables 2A, 2B, 4 and S26, places in Table S2 | `p1_small_tables.py`, `p1_table_1_groups.py` |
| Table 5: tests 1 to 6 | `p1_run510_analyze.py`; second calculation: `p1_run510_second_calculation.py` |
| Table 5: tests 7 to 10 | `p1_run510_amendment2.py` |
| Tables 3, 6, S24 and S25: groups of layers | `p1_run512_analyze.py`, `p1_layer_groups_summary.py`, `p1_layer_groups_shares.py`, `p1_layer_blocks.py`, `p1_sensory_sharpness.py`; second calculation: `p1_run512_second.py`; texts: `p1_layer_groups_texts.py` |
| Tables 7 and 8, Figures 2 and 4 | `paper/core/make_tables.py`; also `p1_sensory_numbers.py` |
| Tables 9 and S18: token embedding | `p1_layer_zero_all_names.py` |
| Table S1 | `p1_supp_table1_data.py`, `p1_supp_table1_sensory.py`, `p1_table_s1_word.py`, `p1_supp_table1_excel.py` |
| Table S2 | `p1_table_layers.py` |
| Table S3 | `p1_run510_analyze.py`, `p1_new_hidden_words.py` |
| Tables S4, S5, S7, S10, S17, S21 and S23 | `p1_sensory_checks.py` with `p1_robust_cutoffs.py`, `p1_review_checks.py`, `p1_review_checks_2.py`, `p1_review_checks_3.py`, `p1_empty_lists_all_layers.py`, `p1_first_three_layers.py`; second calculation: `p1_review_checks_second.py` |
| Table S6: logit lens | `p1_logit_lens_baseline.py` |
| Table S8 | `p1_review_checks_2.py`, `p1_reader_checks.py` |
| Table S9 | `p1_last_token_controls.py` |
| Table S11: landmark analysis | `p1_landmark.py`, `p1_review_checks_2.py` |
| Table S12 and section 12 | `p1_extra_checks.py`, `p1_reader_checks.py`, `p1_planet_rule_check.py` |
| Table S13 | `p1_wrong_answers.py` |
| Table S14 | `p1_order_of_steps.py`, `p1_order_interval.py` |
| Table S15: first experiment | `exp5_run59_analyze.py` |
| Table S16: periphery | `p1_periphery.py`, `p1_periphery_at_name.py` |
| Tables S19, S20 and S22: scores from 0 to 100 | `p1_related_0_100.py`, `p1_related_0_100_analyze.py`, `p1_related_kinds.py`, `p1_related_empty.py` |
| Tables S27 and S28: wider search, tests 11 to 13 | `p1_run513_analyze.py`, `p1_run513_sensory.py`; second calculation: `p1_run513_second.py` |
| Tables S29 and S30 | `p1_after_review.py` |
| Table S31: search without knowing the hidden word | `p1_rank_at_cue.py`; second calculation: `p1_rank_at_cue_check.py` |
| Table S32: planets and moons | `p1_three_rings.py` |
| Tables S33, S34 and S35: tests of the R-lens, diagnostic values, further checks | `p1_second_review_numbers.py` (the readouts of the R-lens for Table S33 are not in this repository) |
| Table S36: reduced direction of the hidden word | `p1_direction_answer.py` |
| Section 16: other rules for tests 6 and 9 | `p1_control_rule_checks.py` |
| Third experiment (run 5.14): plan and notebooks | `Run 5.14 - test plan.md` with four amendments; `p1_run514_colab (7B only).ipynb`, `p1_run514_colab (13B only, no warnings).ipynb`; `paper/core/run514.py`; summary: `Run 5.14 - summary.txt` |
| Tables 10 and S37 to S42 (tests 14 to 19) | `p1_run514_analyze.py`, `paper/core/analyse514.py`, `p1_run514_tables.py`; second calculation: `p1_run514_second_corrected.py` |
| Tables 11, S43 and S44 (tests 20 to 26) | `p1_run514_amendment3.py`, `p1_run514_amendment4.py`, `p1_run514_more.py`, `p1_run514_list_with_answers.py`; second calculation: `p1_run514_second_corrected.py` |
| Table S45, outcomes, size of the move | `p1_run514_after_review.py` |
| Figure 1 | `p1_figure1_13b.py` |
| Figures 2, 4 and S7 | `p1_figures_v10_sensory.py` |
| Figure 3 | `p1_figure3_v11.py` |
| Figure 5 | `p1_figure_solar_system.py` |
| Figures S1, S2 and S4 | `p1_figures_supp_sensory.py` |
| Figure S3 | `p1_figure_periphery.py` |
| Figure S5 | `p1_figure_layer_groups.py` |
| Figure S6 | `p1_figure_region.py` |
| Figures 6 and S8 | `p1_run514_figures.py` |
| Layer numbers in the Figures 1, 2, 4, 5, S1, S2, S4, S5, S6 and S8, and in the pages (version 3) | `p1_figures_new_layers.py`, `p1_figure5_new_layers.py`, `p1_figure_s6_new_layers.py`, `p1_new_layer_numbers_pages.py` |
| Page “Change the hidden word” | `p1_exchange_page_data.py`, `p1_exchange_page.py`, `p1_exchange_page.html`, test: `p1_exchange_page_test.py` |
| Other interactive pages | `p1_table_s1_page.py`, `p1_name_page_sensory.py`, `p1_words_page.py`, `p1_sky_one_map.py`; all prompts: `p1_sky_choose_prompts.py`, `p1_sky_many.py`, `p1_sky_moves.py`, `p1_sky_many_page.py`, tests: `p1_sky_many_test.py`, `p1_sky_moves_test.py` |
| Web version and PDF | `paper/web-and-pdf/` |

## Words in the older files

The plans and programs were written while the study was running, and some names changed later.

| In the older files | In the paper |
|---|---|
| name | cue |
| layer *l* | layer *l* − 1 (layer 0 = token embedding, E) |
| Sun, target word | hidden word |
| own prompt, twin, named twin | first, second and third prompt |
| early | first half of the layers (plan of run 5.10) |
| run 5.9 | first experiment |
| run 5.10 | second experiment |
| run 5.12 | groups of layers |
| run 5.13; its tests 1a, 1b, 2 and 3 | wider search; tests 11a, 11b, 12 and 13 |
| "half" in `p1-sensory-checks-*.json` | sensory layers (the program reuses older programs with another range) |
| investigator | author |
| "CV chat", reviewer | a second session of Claude that checked the plans and the programs |
| run 5.14; its tests 14 to 26 | third experiment; the same numbers in the paper |

## The saved readouts

`p1-run510-7B.npz` and `p1-run510-13B.npz` contain, for every prompt, token and layer, the first 40 words of the J-lens (`top`, as numbers of `forms`) and the exact place of the hidden word (`place`). `offsets` gives the first token of every prompt, `cond` the kind of the prompt (0 = needs the hidden word, 1 = does not need it, 2 = third prompt), and `ok` says whether the model completed it correctly. `near20` contains the 20 nearest words on the word map. `p1-run513-*.npz` contain the exact places of the hidden words, the answers and the control words.

`p1-run514-*.npz` (third experiment). In `-cue.npz` and `-anthropic.npz`, `first_row` gives the first token of every prompt, `place` (layer x pair) the exact place of the word `words[pair_word]` at the token `pair_row`, `top` the first 10 tokens of every list, `following` the 40 most likely next tokens of the model, and `answer` the 8 tokens that the model wrote. In `-exchange-first.npz` and `-exchange-second.npz` (first and second prompts), the conditions are described by `kind` (`clean` untouched, `full` exchange, `without` without the directions of the answers, `only` only these directions, `control` two other words, `random` a random direction, `logit` directions of the logit lens, `place` the tokens before the cue, `whole` the complete state of the cue of the partner), `first` and `last` (layers), `dose`, `where` (tokens), and `like` (the number of the exchange whose length was used). `tokens` (pair x condition x 8) is the text that the model wrote, and `chance` (pair x condition x 2) the natural logarithm of the probability of the first token of the own answers and of the answers of the partner. `measured` lists the conditions whose states were read with the lens; `place` (pair x measured condition x layer x token x word) gives exact places in the list of the lens (token 0 = last token of the cue, 1 = last token of the prompt; word 0 = own hidden word, 1 = hidden word of the partner), and `moved` the distance of the state at the last token of the cue from the untouched state in every layer.

An answer counts as given if an accepted answer stands as whole words among the 8 tokens; capital letters and punctuation are ignored (`paper/core/analyse514.py`, `clean` and `first_position`).

## Credit

The J-lens and its reference code are by Anthropic (Gurnee et al., 2026; https://github.com/anthropics/jacobian-lens, Apache License 2.0). Our program for the calculation of the lens follows this code closely. `paper/core/tests/test_against_reference.py` compares both on a very small model: the matrices are the same. Layer *i* of the reference code is layer *i* in our paper (since version 3) and index *i* + 1 in our files. The two-step prompts in `paper/data/run 5.14/lens-eval-multihop.json` are also from this repository.

## Use of artificial intelligence

The author proposed the questions, decided on the experiments and stated predictions before the second experiment and two later runs. The programs and the prompts were written by Claude Opus 5.6 (Anthropic) under the direction of the author, and other models checked them. The paper describes this in detail.

## License

Code: MIT License (`LICENSE`). Prompts, results, figures, plans and pages: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tokenizer of OLMo 2 is from the Allen Institute for AI (Apache License 2.0). The token numbers of the web texts come from C4 (ODC-BY; Raffel et al., 2020).

## Citation

See `CITATION.cff`. The arXiv number will be added.
