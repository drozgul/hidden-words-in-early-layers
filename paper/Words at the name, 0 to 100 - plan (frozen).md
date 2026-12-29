# Words at the name, 0 to 100: are the words that the J-lens shows in the early layers related to the prompt?

Plan, written on 27 December 2026, 18:08, before any word was scored. Exploratory: the readouts existed already (run 5.10). No Colab run.

**Idea of the investigator** (21 December: "close related or far related or medium related", "0 to 100 categorization"; 27 December: use it for the words at the name, make an HTML page, put link and result into the paper).

**Prompts:** 60 of the 175 new prompts that both models completed correctly (first prompt of each fact), drawn at random with the seed 20261227.
**Words:** the lists of the J-lens (a) at the last token of the name, places 1 to 10 (center), all layers; (b) at the same token, places 11 to 40 (periphery), layers 6 to 10 (7B) and 7 to 12 (13B); (c) at the last token of the prompt, places 1 to 10, all layers. Tokens with the same letters are one word. Signs, numbers and single letters count as "no meaning" without a judge.
**Control words:** for every prompt, 10 words from the lists (a) of prompts of other topics, mixed in.
**Judges:** Claude Fable 5.2 and Claude Sonnet 5.6, separately, with the unchanged instructions of run 5.7. They see the prompt and the words in alphabetical order. They do not see the hidden word, the layer, the token, the place, the model or the aim.
**Score:** mean of both judges (N counts as 0 if the other judge gave a number; N from both = no meaning). Close 75 to 100, medium 45 to 74, far 15 to 44, unrelated 0 to 14. RELATED = 45 or more. Words of the prompt and their forms (rule of the paper) are counted apart, because they show nothing new.

**Questions (descriptive, no pass marks):**
1. How many of the ten words at the name are related in the early layers (6 to 10 in the 7B model, 7 to 12 in the 13B model)? And at the last token of the prompt in the same layers?
2. How many of the planets, moons and unrelated words of the word map are related in the eyes of the judges? (Words at the name, places 1 to 10, all layers; every word once per prompt and model; compared with the control words.)
3. Are words in the periphery as often related as words in the center (early layers, at the name)?
4. (Idea of the investigator, 27 December, 18:05) If none of the ten words in the center is related, does the larger region lead to meaningful words: how often does the periphery then contain at least one related word? Compared with what the control words let us expect.
Agreement of the judges: correlation, and kappa for "related or not". Intervals: 95%, bootstrap over topics.

**Guesses before the result**
| | Investigator | Claude |
|---|---|---|
| 1. Related words among the ten at the name, layers 6 to 10, 7B | more than 5 | 1 to 2 (60%), less than 1 (30%) |
| 2. Planets that are related | more than 75% | 50 to 75% (55%), more than 75% (25%) |
| 3. Periphery compared with center | no guess | less often (85%) |
| 4. Larger region leads to meaningful words | yes ("un-meaninful words which should be looking for with the larger region that might lead us to meaningful words") | yes, in 40 to 70% of these lists |
