# Run 5.12 · Amendment 2, 27 December 2026, 21:02 (written before the run)

**Go of the investigator:** 27 December 2026, about 21:00, "run the google colab".
**What is added:** one cell (5b) after both models and before the zip cell. All other cells are the same (checked by program). For every token of the vocabulary, it calculates the 20 nearest words on the word map of the model, with the rule of the word map of run 5.10. It needs no lens and no prompt. The cell was tested on the Mac against a slow, separate calculation (8 tokens, 0 differences).
**Why:** idea of the investigator (18:36): "check around of this no-meaning-word to look for meaningful word". So far, only the places 11 to 40 of the list were searched. Now the neighbors of the words without meaning on the word map can be searched, too.
**Analysis (exploratory):** the lists at the last token of the name in the early layers in which all ten words have no meaning (57 in the 7B model, 113 in the 13B model; and all lists without a word of the map in all prompts). For every word without meaning, its 10 nearest words of the map. Question: do they contain the hidden word, a planet or a moon more often than for control words?
**Guess of the investigator (18:05):** the larger region of the words without meaning "might lead us to meaningful words".
**Guess of Claude:** no. The words without meaning are mostly signs, and their neighbors do not depend on the name: the hidden word stands among them in less than 2% of the lists (80%), not clearly more often than control words (75%).
