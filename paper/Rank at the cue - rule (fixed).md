# Finding the hidden word at the cue without knowing it: the rule (Paper 1, exploratory)

**Question.** The main analysis looks for a hidden word that is known in advance. Can a simple rule find it among all words that the J-lens shows at the cue in the sensory layers, without knowing it? Proposed by the review of version 6.35 (Claude Fable 5.2, 28 December 2026).

**Data for choosing the rule.** Only the first experiment (7B model, 214 correctly completed prompts, layers 0 to 21). Four rules were compared (program p1_rank_at_cue.py, step "develop"):

| Rule | hidden word first | among the first three | among the first ten | control words, first ten |
|---|---|---|---|---|
| layers | 28.5% | 50.0% | 68.2% | 1.0% |
| layers x rarity | 33.6% | 57.9% | 74.8% | 1.2% |
| places | 29.0% | 50.0% | 65.4% | 1.0% |
| places x rarity | 37.4% | 58.4% | 72.0% | 1.2% |

**Rule:** `layers x rarity`

In words: count in how many sensory layers a word is among the first ten words at the cue, and multiply this number by the rarity of the word, log(N / n). N is the number of all first prompts that the model read in this data set, and n is the number of these prompts at whose cue the word is shown. Words of the prompt are left out. If two words have the same value, the word with the better places comes first. Chosen because it places the hidden word most often among the first ten words, and because it is easy to explain.

**Test data.** 7B model: 220 correctly completed new prompts. 13B model: 433 correctly completed prompts of both experiments, and the 236 new prompts alone. Reported: the share of the prompts in which the hidden word is first, among the first three and among the first ten words of the ranking, with 95% CIs (resamples of the topics), and the same for control words.

**Known before the test.** The reviewer had already reported a rough check with a similar rule on the test data (first: 30.0% and 24.9%; first three: 55.0% and 53.3%; first ten: 75.0% and 74.8%; control words 1.4%). The analysis is therefore exploratory, not a planned test.

**Fixed** on 28 December 2026, before the step "test".
