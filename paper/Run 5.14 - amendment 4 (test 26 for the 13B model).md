# Paper 1, run 5.14: amendment 4 (28 December 2026, 22:26 PST, before any data of the 13B model)

**Why:** test 23 (amendment 3) compares layers of the same prompt. It has a limit: the exchange moves the state further where the value of the hidden word is higher. Test 26 is stricter. It compares different prompts in the SAME layer, and it holds the length of the move constant.

**Question:** does the reading of the J-lens predict in which prompts the exchange works?

**Test 26 (13B model only):** exchange in one layer only, dose 2, first prompts, facts of the second experiment, all sensory layers (0 to 24). Linear regression inside every layer: partner's answer (yes or no) = mean of the layer + a x (hidden word shown at the cue in this layer) + b x log2(length of the move). Passed if a is at least 15 percentage points and its 99% interval (10,000 resamples of the topics) lies above 0.

**In the 7B model (exploratory):** a = 26.9 points (99% interval 17.3 to 33.6); without the length of the move 32.1 points. In layers 6 to 17, the exchange changed the answer in 44% to 59% of the prompts that show the hidden word in this layer, and in 3% to 24% of the prompts that do not show it.

**What we may say if it is passed:** where the J-lens shows the hidden word, the exchange of this word works more often, also with moves of the same length. The reading and the use belong together. It is a relation between prompts and no proof that the untouched model uses the word.

**Guess before the run:** investigator: none. Claude (Opus 5.6): passed 75%.

**How:** `scripts/p1_run514_amendment4.py`; second calculation with separate code: `scripts/p1_run514_amendment4_second.py` (equal in the 7B model). Everything else stays as it is.
