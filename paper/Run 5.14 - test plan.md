# Paper 1, run 5.14: test plan

**The cue alone, Anthropic's prompts, and the exchange of the hidden word (Portugal becomes Spain)**

Written on 28 December 2026, before the run. The exchange "layer by layer" is an idea of the investigator. The cue alone, the long opening, Anthropic's prompts and most of the controls were proposed by two reviewers (Claude Opus 5.6 and Claude Fable 5.2, 28 December). Claude Fable 5.2 also checked a draft of this plan and of the program, and its corrections are included. The investigator agreed to all three parts, gave no guesses ("i will not give my guess"), and allowed the run on Google Colab ("you can run experiment in google colab").

## 1. Questions
1. Does the J-lens show the hidden word at the cue when there is no question, and when the cue stands later in a text?
2. Does it also show the hidden words of Anthropic's own two-step prompts at the cue, and is this different for names and for descriptions?
3. Does the answer follow the hidden word that can be read at the cue, when this word is exchanged?

## 2. Models, lens, rules
- OLMo-2-1124-7B-Instruct and 13B-Instruct (fixed versions), the unchanged J-lenses of runs 5.8 and 5.10. Layer l = the state after l blocks (0 = token embedding).
- First third of the layers: 0 to 10 (7B), 0 to 12 (13B). Sensory layers: 0 to 21 (7B), 0 to 24 (13B). Workspace layers: 22 to 28 (7B), 25 to 32 (13B).
- Shown = among the first ten of all 100,278 tokens. Control words = the hidden words of the other correctly completed facts of the same topic, without words of the prompt.
- Intervals: 10,000 resamples of the topics. Every model is tested alone.

## 3. Part 1: the cue alone, and the cue later in the text
- **Prompts:** all 677 facts. (a) The first and the second prompt, as before. (b) The cue alone, for example "Fact: The next topic on this short list is Vasco da Gama". Of three neutral openings (6, 10 and 15 tokens), the one is used that puts the cue closest to its place in the first prompt. The cue has the same tokens in all facts. (c) Both prompts after one neutral paragraph of 46 tokens, which is the same for all facts.
- **Main facts:** first prompt completed correctly in run 5.10 (7B: 220 new facts; 13B: 433 facts).
- **Test 14:** hidden word shown at the cue, first third: cue alone minus first prompt. Passed if the whole 95% interval lies between -10 and +10 points.
- **Test 15:** the same for the first prompt after the paragraph minus the first prompt without it.
- **Also reported:** sensory layers, control words, second prompts; and the results for prompts in which the hidden word is, or is not, among the 40 most likely next words of the model at the cue.

## 4. Part 2: Anthropic's two-step prompts
- **Prompts:** the 93 prompts of `lens-eval-multihop.json` (Anthropic, Apache License 2.0). Usable: the hidden word is one token in OLMo-2 and does not stand in the prompt (80 prompts).
- **Cue:** the shortest part of the prompt that is enough to determine the hidden word. Three raters (Claude Opus 5.6, Fable 5.2, Sonnet 5.6) marked the cue and its kind without seeing each other's lists. The majority decides; if all three ends differ (1 prompt), the middle one is taken. Kind: 30 names or keywords, 50 descriptions.
- **Test 16:** first third, all usable prompts. Passed if both differences are at least 20 points and their 99% intervals are above 0: (i) hidden word shown at one of the tokens of the cue minus shown at the last token of the prompt; (ii) at the cue, hidden word minus control words (the hidden words of the other prompts). Resamples of the hidden words (prompts with the same hidden word stay together).
- **Also reported:** only the last token of the cue; all layers (first word, first ten words); only prompts that the model completes correctly; names compared with descriptions.

## 5. Part 3: the exchange
- **Pairs:** two facts with the same kind of question (for example "the capital of the country"), another hidden word and another answer, both completed correctly by the model in the earlier runs. The partner was drawn at random (fixed seed) within the same experiment. Words with two meanings (Dakota, Carolina, Congo, Korea, Washington, Georgia) are not used as partners, and the partner's word is never a right answer of the second prompt. 7B: 127 pairs of the first and 124 of the second experiment; 13B: 121 and 136.
- **Exchange:** "patching in lens coordinates" of Gurnee et al. (2026) at all tokens of the cue: the state h gets h + V (swap(c) - c), with c = V+ h and V = the two J-lens directions (we use directions of length 1). Clamped: in every layer of the block, the two values are set to the exchanged values of the untouched run. Dose 0.5, 1, 2 and 4 = strength of the exchange (1 = their standard, 2 = also used by them).
- **Blocks:** (a) all sensory layers; (b) only the first third.
- **The same distance for all controls:** the exchange moves a state by a certain distance. In every control below, the states are moved by exactly this distance (times the dose) in another direction, and they are held there in every layer of the block.
- **Controls of the same distance:** a move from one other word to another other word (for example from Greece to Norway; if possible with the same kind of question, otherwise from the same topic); the logit lens directions; one random direction; and the same move at the tokens directly before the cue.
- **Two parts of the move:** without the directions of all accepted answers of both facts (first token of every answer), and only these directions.
- **Other conditions:** every single layer, and from every layer on to the end of the sensory layers (dose 1 and 2, with controls); the original method (all tokens, workspace layers), and all tokens in the sensory layers or in all lens layers; the cue in the workspace layers; the whole state of the cue from the partner's prompt (the cues can have different lengths and are aligned at their last token). In the second prompts, a part of these conditions is left out.
- **Outcome:** the next 8 tokens, always the most likely one. "Partner's answer" = an accepted answer of the partner is written, and no accepted answer of the fact itself stands before it. "Answer lost" = no accepted answer of the prompt itself is written.
- **Facts counted:** the untouched run of this session completes the prompt correctly.
- **Choice of the dose, only with facts of the first experiment, for each model and block:** the dose with the largest difference in partner's answers (exchange minus control move), among the doses at which at most 10% of the second prompts lose their answer. Equal values: the smaller dose. If no dose fulfils this: dose 1.
- **Tests with facts of the second experiment** (a = sensory layers, b = first third). The results for dose 1 are reported in every case.

| Test | Comparison | Passed if |
|---|---|---|
| 17 the answer follows | partner's answer, first prompt: exchange minus control move | at least 20 points, 99% interval above 0 |
| 18 not only through the answer | the same, exchange without the directions of the answers minus control move | at least 10 points, 99% interval above 0 |
| 19 specific | answer lost, second prompt: exchange minus control move | upper limit of the 95% interval below 10 points, and at most 10% of the answers lost under the exchange |

- **What we may say:** 17, 18 and 19 passed: the hidden word that can be read at the cue can be used by the model for its answer. This does not show that the untouched model needs this word. 17 without 18: the directions of the answers may explain the effect. 17 without 19: the change also harms prompts that do not need the word. 17 not passed: the word can be read, but moving its direction does not change the answer. Every result is reported.
- **Description:** curves over the layers and over the dose (wanted effect, unwanted effect, control), results by kind of question, the place of both hidden words at the last token, and the distance that every condition really moved the states.

## 6. Guesses before the run
| | Investigator | Claude (Opus 5.6) |
|---|---|---|
| Test 14, cue alone | no guess | passed: 65% |
| Test 15, long opening | no guess | passed: 60% |
| Test 16, Anthropic's prompts | no guess | passed: 70%; at the cue, names 55%, descriptions 20% |
| Test 17a / 17b | no guess | passed: 60% / 25%; partner's answer in about 35% and 15% |
| Test 18a / 18b | no guess | passed: 45% / 20% |
| Test 19a / 19b | no guess | passed: 55% / 75% |

## 7. Checks before the tests are read
1. Fingerprints of the lens files (in the program).
2. The first prompts are completed as in run 5.10 (right or wrong) in at least 95% of the facts.
3. At the cue of the first prompts, the hidden word is on the same side of place 10 as in run 5.13 in at least 98% of the pairs of token and layer.
If a check fails, we say so and look for the reason before the tests are interpreted.

## 8. Rules
- The program, the inputs, the analysis programs and this plan are frozen with SHA-256 before the run. Changes after that are written down as amendments.
- A second program with separate code, also written before the run, calculates the results of the tests again.
- Tests of the programs before the freeze: with a tiny random model, 206 (7B layout) conditions and places and 9 completions of eight tokens were calculated again by hand (the same for the 13B layout); the analysis was tested with invented data; Claude Fable 5.2 repeated the checks of an earlier draft with its own code and found no error that changes a result.
- Costs: one A100, 30 to 60 minutes, about 5 to 15 units. A copy of the results is saved in the Google Drive (folder New).
