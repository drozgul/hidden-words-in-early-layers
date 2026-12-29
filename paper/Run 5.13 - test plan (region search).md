# Run 5.13: how wide must the search be? The region behind the first ten words (Paper 1)

**Question.** In layer 5 of the 13B model, the J-lens did not show Portugal and Lisbon for the cue Vasco da Gama, but both stood just behind (places 65 and 62 at "ama", 77 and 87 at "da"). In layer 6, both were shown. The investigator presumed this and proposed a region search (28 December 2026). Does a wider region help in all prompts, or does it only find more wrong words? And does the answer come together with the hidden word?

**Why a new run.** The earlier runs saved the first 40 words of every list and the exact place of the hidden word. The places of the control words and of the answers beyond place 40 are not known.

**Models, lenses, prompts.** OLMo-2-1124-7B-Instruct and 13B-Instruct, bfloat16, with the saved J-lenses of Paper 1. No new lens, no new prompts: the 677 facts of both experiments, first prompt (needs the hidden word) and second prompt (does not need it).

**What is saved, for every token and every layer:** the exact place and the J-lens value of the hidden word, of the expected answers, and of all hidden words and answers of the same topic (control words); the values at places 1, 10, 40, 100 and 1,000; mean and SD of all 100,278 values. At the tokens of the cue and at the last token also the first 200 words.

**Test sets, as in run 5.10.** 7B: the 220 new prompts completed correctly. 13B: the 433 prompts of both experiments completed correctly. The first experiment of the 7B (214 prompts) is reported as a description. Region = the first K words of the list. Search in the first third of the layers (0 to 10; 0 to 12), **at the tokens of the cue and also at every token of the prompt** (wish of the investigator: "we should also check all tokens, not only cue"). Control words: the hidden words of the other correctly completed prompts of the topic, once per fact; words of the prompt and words that begin like a piece of the prompt count as not found (rule of the paper). For the answers: the answers of these other prompts.

**Tests, each model alone** (95% intervals: 10,000 resamples of the topics).
- **Test 1, a wider region:** hidden word minus control words is larger with the first 100 words than with the first 40 words. **1a** at the cue, **1b** at every token. Passed = lower end of the interval of the gain above 0.
- **Test 2, the answer is near, too:** in the layer directly before the hidden word is first shown (first ten words) at the cue, the expected answer is among the first 100 words more often than the answers of other prompts. Passed = difference at least 10 points and lower end of the interval above 0. Prompts with a one-word answer whose hidden word is first shown in the first half of the layers, but not in layer 0. Search at the cue.
- **Test 3, the order:** the hidden word enters the first 100 words at the cue in an earlier layer than the answer more often than the other way round. Passed = lower end of the interval of the share above 50% (first half of the layers; only prompts in which the two first layers are different; a word that never enters counts as later).

**Descriptions without a pass mark.** All widths from 10 to 2,000 words for hidden words and control words; every single layer; the earliest layer in which hidden words exceed control words by 20 points, for every width; places of hidden word and answer in the four layers before the first appearance; the same for the second prompt.

**Known before the run.** Share of the hidden words at the cue in the first third, by width (from the saved places): 7B new prompts 63.6% (10 words), 81.8% (40), 90.0% (100), 98.6% (1,000); 13B 57.5%, 76.0%, 85.2%, 97.2%. Control words: 6.9% and 8.3% with 40 words; wider unknown. One layer before the first appearance, the hidden word is among the first 100 words in 83.1% and 89.5%. Answers: only the first 40 words are known. One prompt (Vasco da Gama, 13B, layers 0 to 6) was calculated completely.

**Guesses, before any result.**
| | Investigator | Claude |
|---|---|---|
| Test 1: is the difference larger with 100 words than with 40? | yes, larger | about the same; passed in the 7B 30%, in the 13B 35% |
| Test 2: answers among the first 100 words, one layer before | more than 75% | 35% (7B) and 40% (13B); passed in both 85% |
| Test 3: which word enters first? | no fixed order | the hidden word in about 65%; passed in both 75% |

**Check of the run.** The places of the hidden words must agree with run 5.10 (at least 95% of the places within 1%, or 1 place; small differences are expected, because the prompts are read one by one and not in groups).

**Costs.** One A100, about 10 to 15 minutes, about 3 to 4 units. The lens files are in the Google Drive of the investigator, who must allow the access at the start.

**In the paper.** One or two sentences in "Place in the list and search of the periphery", one figure or table in section 17 of the supplement. We report the result, whatever comes out.

**Programs.** p1_make_run513_notebook.py (notebook p1_run513_colab.ipynb), p1_test_run513_cpu.py (test with a tiny model; 3,519 places calculated by hand, 0 different), p1_run513_analyze.py (analysis), p1_run513_test_synthetic.py (test of the analysis: invented data, a slow calculation of its own, and the 40-word values of Table S16; all passed).

**Frozen** on 28 December 2026, before the run. The digital fingerprints are in "Run 5.13 - SHA-256 of the frozen files.txt".
