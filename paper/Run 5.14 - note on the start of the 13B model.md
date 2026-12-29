# Paper 1, run 5.14: note on the start of the 13B model (29 December 2026, 07:12 PST, before any data of the 13B model)

- Colab gave an A100 at 07:07 PST (third attempt of the morning). The notebook is "p1_run514_colab (13B only, no warnings).ipynb" (amendments 1 and 2).
- One small change in the first cell: `drive.mount("/content/drive", timeout_ms=1800000)`. The question about the Google Drive waits 30 minutes instead of 2. The program in the second cell is unchanged.
- A second version of the notebook for a GPU with 24 GB was prepared and tested, in case no large GPU is free ("p1_run514_colab (13B, small GPU).ipynb"; with a very small model, all 309,727 numbers were equal). It has not been used.
