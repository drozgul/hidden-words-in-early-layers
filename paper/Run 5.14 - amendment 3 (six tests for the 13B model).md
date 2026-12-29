# Paper 1, run 5.14: amendment 3 (28 December 2026, 22:15 PST, before any data of the 13B model)

The results of the 7B model are known. The 13B model has not been run: Colab had no A100 and no G4 GPU free in the evening of 28 December. The run starts only after the investigator has read this page. They can still add their guesses before the start.

## What we learned from the 7B model
- **The rule for the dose was built on a wrong assumption.** We had assumed that the second prompts (which do not need the hidden word) keep their answer. The rule therefore chose the dose at which at most 10% of them lose it. In the 7B model, this was dose 0.5, and this dose hardly changes any answer (4.8%). Tests 17 and 18 were not passed at the chosen doses.
- **At the standard strength (dose 1), which the plan reports in every case,** the model wrote the answer of the partner in 38.7% of the prompts, and never after the control move.
- **The second prompts did not break; their answers changed their meaning.** For example, "The water on which cargo ships were attacked by the Houthis is the" was completed with "Red Sea" before, and with "Baltic Sea" after the exchange of Yemen for Denmark.
- **The control move is no neutral control at high doses.** It writes another word into the cue, and the model then often gives the answer of this word (52.0% at dose 2). A random direction of the same length does not do this (0.0%).

These points were found after the data were seen. In the 7B model they are exploratory. For the 13B model, we fix them here as tests.

## Tests 20 to 25 (13B model only)
Facts of the second experiment; exchange at the cue in all sensory layers; 99% intervals over topics (10,000 resamples). A test is passed if the difference reaches the pass mark and its interval lies above 0.

| Test | Comparison | Pass mark | 7B model (exploratory) |
|---|---|---|---|
| 20 | Partner's answer, dose 1: exchange minus control move | 20 points | 38.7 and 0.0 |
| 21 | Partner's answer, dose 1: exchange without the directions of the answers minus control move | 10 points | 15.3 and 0.0 |
| 22 | Answer of the second control word, dose 2: control move minus random direction (only facts for which this answer is known) | 20 points | 52.0 and 0.0 |
| 23 | Exchange in one layer only, dose 2, partner's answer: layers in which the J-lens shows the hidden word at the cue minus the other sensory layers of the same prompt | 10 points | 34.7 and 12.0 |
| 24 | Partner's answer, dose 1: J-lens directions minus logit lens directions (moves of the same length) | 20 points | 38.7 and 1.6 |
| 25 | Answer of the second prompt lost, dose 2: exchange minus random direction | 10 points | 24.7 and 6.7 |

## What we may say
- 20 passed: the word that is written along its J-lens direction at the cue can decide the answer. 21 passed: this does not work only through the direction of the answer.
- 22 passed: this is true for any word, not only for the partner.
- 23 passed: the exchange works better in the layers in which the word can be read. A limit: the exchange is also larger there, because the value of the hidden word is higher.
- 24 passed: the J-lens finds directions that matter for the model, and the logit lens finds them less well.
- 25 passed: the model also uses the hidden word when the question does not need it.
- Every result is reported, also if a test is not passed. Tests 14 to 19 stay as planned and are reported first.

## Guesses before the run
| Test | Investigator | Claude (Opus 5.6) |
|---|---|---|
| 20 | no guess (they had said this for the whole run) | passed: 75% |
| 21 | | passed: 60% |
| 22 | | passed: 80% |
| 23 | | passed: 75% |
| 24 | | passed: 75% |
| 25 | | passed: 65% |

## What stays the same
The program, the inputs and the analysis of tests 14 to 19. The new tests are calculated by `scripts/p1_run514_amendment3.py` (with functions of `scripts/p1_run514_more.py`). Both were tested with the results of the 7B model.
