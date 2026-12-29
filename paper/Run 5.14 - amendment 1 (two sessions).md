# Paper 1, run 5.14: amendment 1 (28 December 2026, 21:15 PST, before any data)

**What happened:** Colab had no A100 and no G4 GPU free in the evening of 28 December (several attempts between 21:04 and 21:14). It connected the notebook to an L4 and a T4 instead. On these machines nothing was calculated.

**What we change:** the two models run in two sessions. The 7B model runs on an L4 (24 GB), and the 13B model later on an A100 or a G4. The plan tests every model alone; the sessions do not influence each other.

**How:** `scripts/p1_make_run514_one_model.py` copies the frozen program word for word and changes only its start part: the memory check, the lens file that is copied, and the model that is run. The plan, the inputs, all calculations and the analysis are unchanged.
