# ESE 4020 MLB attendance project — final analysis package

The experiments and paper are complete; the video URL and actual contribution statement still need author input. The paper uses the unmodified NeurIPS 2026 style retrieved from a public mirror at https://github.com/WuizaKaseiyo/paper-templates/blob/main/neurips2026/neurips_2026.sty (header date 2026-01-29). The official template archive could not be downloaded directly; compare with the official Overleaf template if desired. This is a course preprint, not a NeurIPS submission or accepted publication. The compiled paper has five pages of main text, one page of acknowledgments/references, and nine appendix pages. Do not submit until placeholders are replaced.

## Finalize paper
1. Upload `paper.tex`, `neurips_2026.sty`, and `paired_gains.pdf` to Overleaf. Set `paper.tex` as main file and use pdfLaTeX. Alternatively compile `pdflatex paper.tex` twice locally.
2. Replace the first-page video placeholder with the actual hosted URL (use `\url{...}` or `\href{...}{Watch video}`). Replace the contribution placeholder with the actual work by each member. Review all claims and read both cited articles.
3. Publish the accompanying code/results to the existing GitHub repository, then remove the baseline-only caveat in the code link. Do not put raw data or credentials in the repository. Confirm the Retrosheet terms and attribution for public sharing.
4. Compile again, verify main text remains within six pages, and submit as `paper.pdf`.

## Reproduce (do not retune on 2025)
The source is the user's original `Game Info Feedback.zip` containing `gameinfo.csv`; SHA-256 is in `results/frozen_protocol.json`. The ZIP is not redistributed here. `run_ablation.py` computes ridge models using data through 2024 only. `finish.py` adds random forests and freezes the protocol before test scoring. Use a fresh directory for verification runs, not the supplied results directory. For the original data and installed Python dependencies:

```sh
python -m pip install -r requirements.txt
python run_ablation.py --gameinfo '/path/to/Game Info Feedback.zip' --output results
python finish.py --gameinfo '/path/to/Game Info Feedback.zip'
python finish.py --gameinfo '/path/to/Game Info Feedback.zip' --test
```
The last command is guarded against accidentally rescoring an existing test result. Reproduction should check the recorded protocol and never change parameters based on the holdout. The original frozen code/data hashes are preserved. Random forests use scikit-learn 1.8.0, 64 trees, seed 42, max_features=.5, two tuning configurations (10,20) and (16,10). All results and game-level predictions are included; `results/results.json` is ridge-only development; `results/development.json` is the full development record; `results/test_2025.json` is the locked test. The first 2025 scoring was completed after `frozen_protocol.json` was written. Raw ATH code is not mapped to OAK; the prespecified sensitivity subset excludes ATH and TBA home games. No results were used to modify models after test scoring.

`make_figure.py` recreates the manuscript figure from saved JSON; table values in paper.tex were generated directly from those same files.
