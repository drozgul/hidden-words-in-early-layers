# Run 5.10 · Hidden words in the early layers: new prompts and a second model

**Paper 1.** Investigator: Mustafa Ozgul, M.D. Written with Claude on 26 December 2026, before the run. DRAFT 1 and DRAFT 2 are in "Previous versions".

## 1. Why this run
Run 5.9 showed hidden words and their planets in the early layers. We found this after looking at the data. Now we test it with new prompts and in a second model. Everything below is fixed before we see any result.

## 2. Words we use
- **Sun:** the hidden word. **Shown:** in the J-lens top 10 at some token of the prompt.
- **Planet:** a shown word that has the hidden word among its 10 nearest words on the word map of the model. Left out: words of the prompt, pieces of them ("snow" in "snowmen"), other forms of the hidden word.
- **Control words:** the hidden words of the other right facts of the same topic, counted in the same way in the same prompt.
- **Early:** the first half of the layers (7B: 0 to 15; 13B: 0 to 19). **First third:** 7B 0 to 10; 13B 0 to 12.
- **Own prompt:** needs the hidden word. **Twin:** same name, does not need it. **Named twin:** the twin with the kind in front ("For that country, ...").

## 3. Models and prompts
- OLMo-2-1124-7B-Instruct: 347 new facts (own, twin, named twin). J-lens of run 5.8 (64 texts).
- OLMo-2-1124-13B-Instruct: the same 347 new facts and the 330 facts of run 5.9. J-lens from 32 texts (recipe of run 5.5).
- Two independent AI readers checked all 359 first facts: 12 were left out, 204 were corrected, 9 by hand. Every fact passed the program checks again. No name is from run 5.9.
- Analyzed: facts whose own prompt is answered right (an accepted answer within the next 8 tokens).

## 4. The six main tests (for each model separately)
| Test | What we compare | Pass |
|---|---|---|
| 1 | hidden word itself, early, minus control words | at least 30 points, 99% interval above 0 |
| 2 | planet, early, minus control words | at least 20 points, 99% interval above 0 |
| 3 | hidden word or planet, first third, minus control words | at least 20 points, 99% interval above 0 |
| 4 | (last token: own minus twin) minus (at the name: own minus twin) | at least 20 points, 99% interval above 0 |
| 5 | at the name: own minus twin | 95% interval inside -10 to +10 points |
| 6 | hidden word reaches the last token, minus the share of its planets that reach it | at least 20 points, 99% interval above 0 |

Tests 4, 5 and 6 are tests A, B and C of DRAFT 2. In test 6 a planet now has the same definition as everywhere else.

## 5. The R-lens (7B only; for a later paper, not for paper 1)
The R-lens (Blank, Bhatia, Nanda 2026) is built from the same 64 texts and reads the same prompts.
- **R1:** hidden word itself, first third, R-lens minus J-lens: at least 5 points, 99% interval above 0.
- **R2:** test 2 with the R-lens.

## 6. Descriptions (no pass or fail)
Hidden word not shown itself: how often is a planet shown? · itself at the last token, early · twin and named twin · new facts only, without names from older runs, without flagged facts, places and other topics · blocked name (13B) · results layer by layer.

## 7. Is the run valid?
- 7B: the top-25 lists of 100 old prompts agree with run 5.8 in at least 97% of the words.
- Lens program: numeric check between 0.9 and 1.1. The R rules change the model's own numbers by less than 0.001.
- 13B: an empty block changes nothing; blocked weights are exactly 0.
- At least 100 facts answered right, otherwise the tests of this model are not interpreted.
- If a check fails: stop, write it down, ask the investigator.

## 8. Statistics
Bootstrap over topics, 10,000 draws; own, twin and controls stay together. Five difference tests with 99% intervals (0.05 / 5); test 5 is an equality test with a 95% interval. Each model is reported, whatever comes out.

## 9. Guesses before the run
| Test | Investigator (own words, 26 December) | Claude, 7B | Claude, 13B |
|---|---|---|---|
| 1, 2 | "Yes, both" | 98%, 96% | 92%, 88% |
| 3 | "Yes" | 96% | 86% |
| 4 (A) | "yes." | 93% | 85% |
| 5 (B) | "Similar, probably statistically not significant." | 70% | 65% |
| 6 (C) | "This is possible but not always necessary" | 91% | 80% |
| 13B | "i expect similar results" | | |
| R1 | "Yes, more" | 45% | |
| R2 | not asked | 93% | |

## 10. Cost and stops
- One A100 session per model. 7B about 1.5 hours, 13B about 2 hours; together about 40 to 45 Colab units.
- Stop if Colab asks to buy units, if a check fails, or if a session is lost twice. Claude never ticks "I'm not a robot".
- The investigator said "feel free to run R-lens too" and "please run google colab" (26 December 2026).

## 11. What we may say afterwards
- Tests 1 to 3 pass in both models: hidden words and planets can be identified in the early layers of two models of one family.
- They pass in one model only: we say so, and do not generalize.
- They do not pass: the result of run 5.9 was not confirmed, and the paper says this first.
