# Check of all 677 facts by two other models: plan, fixed before the check (27 December 2026)

**Why.** The prompts were written by Claude Opus 5.6. The 359 new facts were checked once, by two other sessions of the same model, before the run. The 330 facts of the first experiment were checked only by the program and by their author model. Two other models now read all 677 facts. The data exist already; this is an exploratory sensitivity analysis. The rules below were fixed before any verdict was known.

**Who.** Claude Fable 5.2 and Claude Sonnet 5.6, each all 677 facts, in three separate sessions per model (three lists, random order, new numbers). They do not see results, marks, experiment or the other model's verdicts. They may use the web for single facts.

**Positive control.** 30 wrong facts are hidden in the lists (15 with a wrong answer, 15 with a wrong hidden word). The checkers know that wrong facts exist, but not which or how many. We report how many of the 30 each model found.

**Verdicts.** For prompt 1 (name -> hidden word -> answer) and prompt 2: ok, doubtful, wrong.

**Rules for the analysis.** The frozen analysis program (p1_run510_analyze.py) is run again, for the 7B model (second experiment), the 7B model (first experiment) and the 13B model (both experiments):
- S1 (strict, main): without every fact for which at least one of the two models gave "doubtful" or "wrong" for prompt 1 or prompt 2.
- S2: without every fact for which at least one model gave "wrong" for prompt 1 or prompt 2.
We compare: hidden word itself and hidden word or planet in the first third and in the first half of the layers, the control words, and tests 1 to 6. "The result stays the same" = every test that was passed is still passed and the share for the hidden word in the first third changes by less than 5 percentage points.

**No fact is changed or deleted** in the main analysis. If a fact is clearly wrong, it gets a note in Table S1.

**Claude's guess (before the check):** S1 leaves out about 15% of the facts, S2 about 3%; each model finds at least 27 of the 30 wrong facts; the result stays the same (90%).
**Guess of the investigator:** (asked while the check is running)
