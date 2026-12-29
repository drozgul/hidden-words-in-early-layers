# Amendment 1 to run 5.12 (27 December 2026, before any result)

**What happened.** The first start (17:02 to 17:09, A100) was stopped by hand while the notebook was waiting for the lens files: 51 of 1,040 MB had arrived after six minutes. The line of the investigator sends about 1 MB per second, and the GPU would have waited for about one hour. Nothing was calculated and no result was seen.

**Change.** The investigator uploads the two lens files to their Google Drive (folder "New"; their idea, also useful for later runs). The notebook gets one new cell (3b), which connects the Drive and copies both files to /content. All other cells are unchanged, and the program still checks both files with their SHA-256 numbers. Notebook: `p1_run512_colab (Drive).ipynb`.
