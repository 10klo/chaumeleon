# Experiment II: "Will the Real Slim Shady Please Stand Up?"
**Manifold-Preserving Causal Behavioral Cloaking**

## Quickstart (Local Verification)

```bash
cd real-slim-shady
.venv/bin/pytest -v tests/
```

### Run Smoke Verification
```bash
.venv/bin/python train_cloaker.py --track cmu --sweep smoke
.venv/bin/python adaptive_eval.py --track cmu --smoke
.venv/bin/python plot_figures.py
```

### Run Full Targeted Pareto Sweep Locally (~10-15 min on GTX 1650)
```bash
.venv/bin/python train_cloaker.py --track cmu --sweep pareto --resume
.venv/bin/python adaptive_eval.py --track cmu --resume
.venv/bin/python plot_figures.py
```

### Run Full 64-Point Table 4 Sweep on Colab Pro
Open `colab_runner.ipynb` in Google Colab, set `GITHUB_TOKEN` (fine-grained PAT with `Contents: Read-only` scoped to `chaumeleon`) and `GITHUB_REPO` in Colab Secrets, and run all cells. Outputs persist to Google Drive (`/content/drive/MyDrive/chaumeleon/`) with `--resume`.
