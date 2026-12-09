# AgenticCall — code and data

Companion repository for the paper

> **AgenticCall: A Real-Time Multimodal Framework for Detecting AI-Agent Impersonation in Live Video Communication**
> Sathish R and Ambika M

It contains the reported result data for every table and figure, the configuration used in the paper, the evaluation and statistical-testing code, the streaming decision rule, the RTC degradation pipeline, latency measurement utilities, a leakage-audit tool and the scripts that regenerate the figures.

## Repository layout

```
agenticcall-code/
├── configs/
│   ├── agenticcall.yaml          # windows, features, model settings, decision rule, losses, training, statistics
│   └── rtc_degradations.yaml     # training augmentation P_RTC and evaluation / platform conditions
├── data/
│   ├── results/                  # one CSV per table of the paper and supplement (see mapping below)
│   └── splits/                   # split manifest template and access instructions
├── figures/                      # vector PDFs of all figures (generated)
├── scripts/
│   ├── make_figures.py           # regenerates every figure of the paper and supplement
│   ├── evaluate_predictions.py   # metrics + paired bootstrap / permutation tests from per-call scores
│   └── leakage_audit.py          # participant / persona / generator / conversation overlap audit
├── src/agenticcall/
│   ├── metrics.py                # EER, ROC-AUC, TPR at fixed FPR, FPR at fixed TPR, F1, ECE
│   ├── stats.py                  # class-stratified paired bootstrap, paired permutation test, Holm-Bonferroni
│   ├── streaming.py              # sliding windows, temperature scaling, smoothing, consecutive-window alert
│   ├── rtc.py                    # RTC degradations: codec (ffmpeg), noise, packet loss, jitter, AV offset
│   └── timing.py                 # latency percentiles, RTF, throughput, critical-path latency
└── tests/test_toolkit.py         # unit tests
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9 or later. `ffmpeg` (with libopus and AMR-WB support) is needed only for codec transcoding in `rtc.transcode`.

## Usage

**Regenerate the figures**

```bash
python scripts/make_figures.py          # writes figures/agc_fig1 ... agc_fig7 (PDF)
```

The script recomputes quantities that the paper derives from other reported numbers (split totals, RTF from latency and window length, throughput, the component sums and critical path of Table 5, relative EER increases, window counts, EER deltas, false-positive rates) and reports any mismatch.

**Evaluate predictions**

Provide one CSV per split with columns `call_id,label,<system_1>,<system_2>,...` (`label`: 1 = AI agent, 0 = human; one calibrated score per system):

```bash
python scripts/evaluate_predictions.py --test test_scores.csv --val val_scores.csv \
    --ours AgenticCall --baseline "AVT late fusion"
```

It prints EER, ROC-AUC, F1, TPR at 1% FPR (threshold fixed on validation data) and FPR at 90% TPR for every system, followed by the paired class-stratified bootstrap 95% CIs (5,000 replicates), paired permutation p-values (10,000 permutations) and Holm-Bonferroni-adjusted p-values.

**Audit split leakage**

```bash
python scripts/leakage_audit.py data/splits/split_manifest.csv
```

**Streaming decision rule**

```python
from agenticcall.streaming import StreamingDetector, num_windows
det = StreamingDetector(temperature=T_star)   # lambda = 0.6, threshold 0.80, k = 3
for z in per_window_logits:
    state = det.update(z)                     # {'p', 'p_bar', 'alert'}
num_windows(60)                               # 58 decision windows for a 60-s call
```

**Tests**

```bash
python -m pytest tests
```

## Result files and paper tables

| File | Paper |
|---|---|
| `table1_splits.csv` | Table 1 — composition of the splits |
| `table2_clean_test.csv` | Table 2 — detection performance and efficiency, clean test set |
| `table3_statistics.csv` | Table 3 — paired statistical comparison |
| `table4_compute.csv` | Table 4 — latency, RTF, throughput, memory and power |
| `table5_complexity.csv` | Table 5 — component complexity, parameters and critical path |
| `cpu_latency.csv` | Section 7.5 — CPU latency |
| `tableS2_latency_budget.csv` | Supplementary Table S2 — target latency budget |
| `tableS4_leakage_audit.csv` | Supplementary Table S4 — leakage audit |
| `tableS6_rtc_eer.csv` | Supplementary Table S6 / Fig. 3a — EER under RTC degradations |
| `tableS7_platforms.csv` | Supplementary Table S7 / Fig. 3b — platform settings |
| `tableS8_unseen_agents.csv` | Supplementary Table S8 / Fig. 4a — unseen agent components |
| `tableS9_ablation.csv` | Supplementary Table S9 / Fig. 4b — ablation |
| `tableS10_early_warning.csv` | Supplementary Table S10 / Fig. 5 — early warning |
| `tableS11_optimizations.csv` | Supplementary Table S11 / Fig. 2b — real-time optimizations |
| `tableS12_fpr_conditions.csv` | Supplementary Table S12 / Fig. S2 — FPR across conditions |
| `tableS13_cases.csv` | Supplementary Table S13 — representative cases |

Metrics are in percent where the column name ends in `_pct`; latencies in milliseconds; memory in GB unless stated otherwise. Values are means over five training seeds where the paper reports mean ± standard deviation.

## Data

The calls are built on the DeepSpeak-Agentic dataset (Barrington, Bohacek and Farid, 2026, arXiv:2606.03686), which must be obtained from its authors under its licence. Raw audio and video are not redistributed here. `data/splits/` describes the split manifest format used by the leakage audit.

## Citation

See `CITATION.cff`.

## Licence

Code: MIT (see `LICENSE`). The DeepSpeak-Agentic data remain under their original licence.
