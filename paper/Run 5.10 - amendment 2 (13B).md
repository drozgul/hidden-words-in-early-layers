# Run 5.10 · Amendment 2 (26 December 2026, 23:45 PST, before the 13B read any prompt)

At this moment the 13B notebook is still calculating its J-lens (about 10 of the 32 texts). It has not read any prompt, and no 13B result exists.

After looking at the 7B results we found four things that were not in the plan. For the 7B they are exploratory. For the 13B we fix them now as planned tests. The six main tests, the prompts and the analysis program do not change.

| Test | What we compare (first prompt of each fact) | Pass | 7B, exploratory |
|---|---|---|---|
| 7 | From a planet to the Sun. Prompts in which a planet is shown in an earlier layer than the hidden word, in the first half of the layers. Share in which the hidden word is shown later in the first half, minus the same share for the other nearest words of this planet that had not been shown yet | at least 20 points, 99% interval above 0, at least 50 prompts | +45.8 (32.3 to 62.9), n 71 |
| 8 | Landmark at layer 10 (7B: layer 8, the same relative depth). Prompts in which the hidden word has not been shown yet. Share in which it is shown by layer 19 (7B: 15), if a planet has already been shown, minus the share if not | at least 10 points, 99% interval above 0, at least 25 prompts in each group | +32.2 (7.0 to 55.3), n 31 and 67 |
| 9 | Prompts with a wrong answer: hidden word itself, early, minus control words | at least 30 points, 99% interval above 0, at least 50 prompts | +65.0 (57.3 to 74.6), n 127 |
| 10 | At the name, prompts completed correctly with a one-word answer: share in which the hidden word is shown before the answer, minus the share in which the answer is shown before the hidden word | at least 20 points, 99% interval above 0, at least 100 prompts | +76.0 (59.9 to 91.5), n 171 |

- Prompts: all facts of both experiments (347 + 330), as in the main analysis of the 13B. Bootstrap over topics, 10,000 draws.
- If several planets appear in the same first layer, test 7 takes the one with the smallest word number (with the mean over all of them the 7B result is the same).
- No prediction for the last token: there the 7B showed no clear order (hidden word first 64, same layer 38, answer first 69). We only describe it.
- Every result is reported, whatever comes out.

**Guesses.** Investigator, before the run, for the 13B in general: "i expect similar results". The investigator was not asked about these four tests (it is late at night). Claude: test 7 90%, test 8 78%, test 9 88%, test 10 93%.
