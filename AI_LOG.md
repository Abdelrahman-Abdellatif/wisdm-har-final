# AI use record

Assistant: Claude (Anthropic), used through a chat/agent interface. The student reviewed the outputs; every
item marked "verified" is backed by an executed test, a script output or an opened source in this repository
or report.

| # | Request | AI proposal | Check | Decision |
|---|---|---|---|---|
| 1 | Describe the dataset | Summary of the 18 activities; first said "three groups" of activities while listing four | Compared with Table 2 of the dataset description | **AI error, corrected** |
| 2 | Write the audit notebook | Loader, integrity checks, RF split experiment | Ran on synthetic data, then on the real data: 15,630,426 rows, equal to the UCI count | Accepted |
| 3 | Interpret the timestamps | Dataset description says "Linux time"; AI suspected time since device start | Audit: 0 % phone/watch overlap, ~552 s median offset | Accepted (the description claim is not used) |
| 4 | Literature search | About 10 "WISDM" papers | Opened every paper page; two used other datasets (old WISDM, UCI-DSA) | **2 AI suggestions rejected** |
| 5 | DeepConvLSTM formulas in the colloquium plan | The AI-written convolution formula summed over all sensor channels (a Conv1d that mixes channels) | Read the reference code (`dl-for-har`, commit 1cbb208): Conv2d with kernel (11,1), so each channel is convolved separately and channels only meet in the LSTM | **AI error, corrected** in the implementation and in the report |
| 6 | Reference code review | Noticed `nn.LSTM` is built without `batch_first=True` while the input is (batch, time, features) | Unit test `test_reference_quirk_makes_windows_depend_on_batch` shows predictions change with batch content; a development run measures the effect | Accepted, deviation documented |
| 7 | Speed up training | Use 60 % overlapping windows for training as in Cavalcante et al. | Benchmark: 2 ms per window per step on CPU, about 3 min per epoch; would not fit the budget | Rejected; non-overlapping training windows used, evaluation windows unchanged |
| 8 | Window normalisation as the main improvement (colloquium H1) | Proposed in the colloquium as W1a | Development fold 0: improved 0.655 vs baseline 0.685 macro-F1. Hypothesis: window normalisation removes the gravity (posture) signal; tested with the ablations clean_only and window_norm_only | **Unsupported assumption detected**; added a variant without it (clean_augment), chosen on development data only |
| 9 | Metric worked examples | Values for macro-F1, ECE, bootstrap, Wilcoxon | Unit test `test_metric_worked_examples` recomputes them | Accepted |
| 10 | Selection rule for the final settings (`freeze.py`) | First version took the mean development macro-F1 over *whatever folds a candidate had*. A learning-rate-1e-4 candidate stopped after fold 0 (the easiest fold) could then win against candidates that also had the hard fold 2 | Code review before the final freeze; per-fold table in `results/freeze/freeze_log.json` | **AI error, corrected**: only candidates with folds 0, 1 and 2 are eligible |
| 11 | Automatic phase-2 script (`after_dev.sh`) | `git add` included the ignored `logs/` folder, so the commit of `frozen.json` silently failed | The guard in `run_final.py` (refuses to run when `configs/`, `src/` or `scripts/` are not committed) stopped all test runs before any test data was read; `test_access_log.txt` has no entry from that attempt | **AI error, caught by a check**; fixed and re-run |
| 12 | Report draft wording | Drafted in simple English by the AI | Student asked for no long dashes and a human, logical style; every number in the report is taken from `results/` by script or checked against it | Accepted after edits |
