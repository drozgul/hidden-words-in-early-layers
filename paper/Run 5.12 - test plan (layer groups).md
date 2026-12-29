# Run 5.12: where are the sensory, workspace and motor layers in our two models? (Paper 1)

**Question.** Do our early layers (first third: layers 0 to 10 in the 7B, 0 to 12 in the 13B; first half: 0 to 15 and 0 to 19) lie before the workspace? The question came from the investigator (27 December 2026).

**Models and lenses.** OLMo-2-1124-7B-Instruct (32 blocks) and 13B-Instruct (40 blocks), bfloat16, with the saved J-lenses of Paper 1 (7B: 64 texts, 13B: 32 texts). No new lens. States h_0 (after the embedding) to h_31 or h_39; the last one is read without a lens.

**Texts.** 200 web texts (C4, validation file 0, documents 30,001 to 30,281) that no earlier run used, start mark + 127 tokens, positions 16 to 126. Both models read the same texts. Also the 677 first prompts of our two experiments.

**What is measured in every layer** (definitions of run 5.1, after Gurnee et al. 2026, section 4.1):
1. **Sharpness:** excess kurtosis of the J-lens readout over the vocabulary, minus the same for 512 random activations with the mean and covariance of this layer.
2. **Persistence:** how often the first word at one token is also the first word at the next token, minus the same for a shuffled partner in the same text. (Check: the same with log probabilities.)
3. **Next word:** how often the first word of the J-lens is the word that the model itself predicts next.
4. **Similarity (only description):** CKA of the lens vectors of 2,000 random tokens between all layers; share of the dimensions that hold 90% of the variance of the lens vectors of 10,000 random tokens.

**Rule for the workspace (the rule of run 5.1, unchanged).** Layers 1 to N-2 in which sharpness and persistence are above half of their maximum and the next word is below half of its maximum; the longest unbroken run, at least 3 layers. Before it: sensory layers. After it: motor layers.

**Tests, each model alone.**
- **Test 1:** the workspace begins after our first third (after layer 10 in the 7B, after layer 12 in the 13B).
- **Test 2:** the workspace begins after our first half (after layer 15 in the 7B, after layer 19 in the 13B).
- Passed = the lower end of the 95% interval of the first workspace layer (10,000 resamples of the 200 texts) lies above this layer. Not passed also if the rule finds no workspace or if 2.5% or more of the resamples have none.

**Descriptions without a pass mark.**
- **How sharp is the border (comment of the investigator)?** Number of layers between the last layer below 25% and the last layer below 75% of the maximum, before the maximum, for sharpness and persistence; compared between the models as a share of all layers.
- **At the name:** in the first third, sharpness at the tokens of the name minus the other tokens of the same prompt (without the start mark, "Fact" and ":"); 95% interval over topics. Also only the tokens before the name, after it, content words of the question, and tokens at the same position in other prompts, because position and kind of word could explain a difference.

**Known before the run.** 7B, run 5.1 (32 other texts, lens from 32 texts): workspace layers 22 to 28; the 7B is therefore partly a repetition. From the saved readouts at the last token (seen today): the first word is the next word in fewer than 5% of the prompts up to layer 19 (7B) and layer 20 (13B), and in more than half from layer 29 (7B) and in layer 38 (13B).

**Guesses, before any result.**
| | Investigator | Claude |
|---|---|---|
| 13B: sensory / workspace / motor | 1 to 14 / 15 to 33 / 34 to 40 | 0 to 23 / 24 to 34 / 35 to 39 |
| First third before the workspace? | yes, in both | yes, in both (95%) |
| Lens sharper at the name? | yes, sharper | yes (75%) |
| Border sharper in the 13B? | yes, sharper | not sure (45% yes) |

**If the borders are gradual,** we write this and add that our models are not very large (7 and 13 billion parameters). This is a possible reason, not a proof.

**In the paper.** One figure in the supplement, one or two sentences in the text, and two rows (workspace, motor layers) in the table with the layers. We report the result, whatever comes out.

**Programs.** p1_layer_groups_texts.py (inputs), p1_make_run512_notebook.py (notebook), p1_test_run512_cpu.py (test with a tiny model and a calculation by hand), p1_run512_analyze.py (rules and analysis), p1_run512_test_synthetic.py (test of the analysis with invented data).
