# Leakage-aware activity recognition on WISDM 2019 smartwatch data

Final examination code for *Intelligent Systems* (2026/2027), Abdelrahman Tarek Ahmed Abdellatif, group KTfmu-26.

**Question.** Does DeepConvLSTM (Bock et al., 2021, as evaluated on WISDM 2019 by Cavalcante et al., 2023)
recognise the 18 WISDM activities better for *people it has never seen* when the data is cleaned, resampled to a
true 20 Hz and augmented, compared with the same model trained on the raw data, and compared with a Random Forest?

Three solutions are compared on the same 11 locked test people, the same windows and the same metrics:

| | Solution | Source |
|---|---|---|
| S1 | Random Forest on statistical window features | WISDM-lab style features (Weiss 2019 dataset description), reference solution |
| S2 | DeepConvLSTM, baseline pipeline (raw rows, global z-score) | Bock et al. 2021 code, `dl-for-har` (MIT), as used by Cavalcante et al. 2023 |
| S3 | DeepConvLSTM, improved (clean 20 Hz data + augmentation, variant chosen on development data) | colloquium plan, W1 + W3 |

## Data (not included in this repository)

1. Download `wisdm-dataset.zip` from the UCI repository, dataset 507:
   <https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset>
   (DOI 10.24432/C5HK59, licence CC BY 4.0). Accessed 4 December 2026.
   SHA-256 of the UCI archive used here: `6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469`;
   of the inner `wisdm-dataset.zip`: `1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695`.
2. Unzip it. You need the folder `wisdm-dataset/` containing `raw/watch/accel`, `raw/watch/gyro` and `activity_key.txt`.

## Results (locked test, 11 unseen people, 5 seeds each)

| Solution | Macro-F1 | Per-person F1 (mean) | Worst person | ECE |
|---|---|---|---|---|
| S1 Random Forest | 0.703 ± 0.001 | 0.678 | 0.188 (1638) | 0.073 |
| S2 DeepConvLSTM baseline | 0.695 ± 0.004 | 0.676 | 0.202 (1638) | 0.069 |
| **S3 DeepConvLSTM improved** | **0.728 ± 0.005** | **0.713** | **0.253 (1638)** | **0.052** |
| S3p planned colloquium variant (window norm + aug) | 0.684 ± 0.011 | 0.672 | 0.235 (1638) | 0.090 |

S3 minus S2: +0.037 per-person macro-F1, 95 % bootstrap interval 0.023 to 0.053, better for 11 of 11 people.
The planned colloquium variant did **not** beat the baseline (negative result, see the report).
All tables: `results/tables/`, all figures: `figures/`.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh /path/to/wisdm-dataset          # locked test with the committed frozen settings, ~4 h on a 4-core CPU
bash run_all.sh /path/to/wisdm-dataset --full   # also re-runs the whole development phase (~+8 h)
```

`run_all.sh` runs the unit tests, builds the windows (and checks the split file), optionally the development
phase and the freezing of all settings, then the locked test (`run_final.py` refuses to run unless `FINAL_RUN=1`
is set and code and `configs/frozen.json` are committed; every access is logged in
`results/final/test_access_log.txt`), the sanity checks, the dataset-challenge tests and `scripts/analyse.py`,
which writes every table and figure. Run at most two training jobs at once on 4 cores: more than that made each
job about five times slower here (thread over-subscription).

## Layout

```
src/wisdm_har/data.py      raw loading, cleaning, 20 Hz resampling, gap handling, windowing (clean and raw pipelines)
src/wisdm_har/splits.py    subject split (seed 2026) and leakage assertions
src/wisdm_har/models.py    DeepConvLSTM (Bock et al. 2021 defaults)
src/wisdm_har/train.py     normalisation, augmentation, training loop
src/wisdm_har/features.py  Random Forest features
src/wisdm_har/metrics.py   all metrics used in the report
scripts/                   build_windows, run_dev, run_rf_dev, freeze, run_final, run_challenge_test, frame_check, analyse
scripts/history/           queue scripts exactly as used during the project
tests/test_pipeline.py     unit tests and sanity checks (python -m pytest -q tests)
splits/splits.json         the exact split (11 test people + 5 development folds)
configs/                   candidate configurations and the frozen choices
results/                   all run outputs (JSON per run), tables; the test access log
figures/                   all report figures
AI_LOG.md                  record of AI assistance and what was verified or rejected
```

## Seeds and determinism

Split seed 2026. Training seeds 0–4 for the final models, seed 0 in the development phase. Python, NumPy and
PyTorch seeds are set in `train.set_seed`, and `torch.use_deterministic_algorithms(True)` is on.

## Credits

* Dataset: G. M. Weiss, WISDM Smartphone and Smartwatch Activity and Biometrics Dataset, UCI, 2019.
* DeepConvLSTM architecture and default hyperparameters: M. Bock et al., *Improving Deep Learning for HAR with
  Shallow LSTMs*, ISWC 2021, <https://github.com/mariusbock/dl-for-har> (MIT licence), read at commit
  `1cbb2088b044cea9a7e0c90561f8bc592b8badc6`. The model was re-implemented, not copied; see `models.py` for the
  one deliberate change (`batch_first=True`).
