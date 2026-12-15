# Qwen2.5-32B-Instruct-AWQ — TASLP extended study (n = 1000; TruthfulQA 817)

Run on the SIT GPU server, one NVIDIA L40S 46 GB shared with another job (vLLM 0.35, AWQ, `HALLU_GPU_UTIL=0.6`), 15 Dec 2026 14:50–17:29 IST.
Labels: majority of three LLM judges (qwen7b, qwen14b-AWQ, granite8b). P = 10 samples, T = 1.0.
Raw reports: `<dataset>_report.json` in this folder; full run outputs and the run log (`qwen32b.log`) in `raw/`. Tables generated from the reports.

Hallucination rate: TriviaQA 0.332 · NQ 0.563 · SQuAD 0.035 · TruthfulQA 0.397

## AUROC (sorted by mean)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA | Mean |
|---|---|---|---|---|---|
| P(True) | 0.909 | 0.791 | 0.552 | 0.748 | 0.750 |
| SelfCheckGPT-NLI | 0.831 | 0.777 | 0.784 | 0.593 | 0.746 |
| Lin EigV (NLI) | 0.834 | 0.772 | 0.773 | 0.603 | 0.746 |
| SINdex++ adaptive + NLI | 0.840 | 0.770 | 0.769 | 0.601 | 0.745 |
| KLE | 0.835 | 0.769 | 0.776 | 0.595 | 0.744 |
| Lin Degree (NLI) | 0.834 | 0.763 | 0.776 | 0.589 | 0.741 |
| SINdex++ + NLI | 0.837 | 0.759 | 0.762 | 0.579 | 0.734 |
| SINdex | 0.838 | 0.740 | 0.756 | 0.580 | 0.728 |
| SINdex++ | 0.838 | 0.739 | 0.755 | 0.580 | 0.728 |
| Lin EigV (embedding) | 0.834 | 0.732 | 0.755 | 0.591 | 0.728 |
| Cluster entropy | 0.833 | 0.739 | 0.728 | 0.593 | 0.723 |
| Semantic entropy (discrete) | 0.824 | 0.769 | 0.658 | 0.609 | 0.715 |
| Semantic entropy | 0.824 | 0.768 | 0.658 | 0.604 | 0.714 |
| Naive entropy | 0.836 | 0.722 | 0.707 | 0.577 | 0.711 |
| Verbalized confidence | 0.799 | 0.699 | 0.596 | 0.705 | 0.700 |

## Paired AUROC difference vs SINdex (bootstrap p-value)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA |
|---|---|---|---|---|
| SINdex++ + NLI | −0.001 (0.73) | +0.019 (0.001) | +0.006 (0.14) | −0.001 (0.56) |
| SINdex++ adaptive + NLI | +0.002 (0.25) | +0.031 (<0.001) | +0.013 (0.038) | +0.021 (0.048) |
| Semantic entropy | −0.014 (0.94) | +0.028 (0.004) | −0.098 (0.99) | +0.025 (0.05) |
| KLE | −0.002 (0.61) | +0.029 (0.001) | +0.021 (0.25) | +0.015 (0.12) |
| SelfCheckGPT-NLI | −0.006 (0.73) | +0.037 (<0.001) | +0.029 (0.21) | +0.013 (0.19) |
| P(True) | +0.071 (<0.001) | +0.051 (<0.001) | −0.204 (1.00) | +0.168 (<0.001) |

## Label sensitivity: SINdex AUROC under each labelling method

| Labels | TriviaQA | NQ | SQuAD | TruthfulQA | Halluc. rate (TQA / NQ / SQuAD / TruthQA) |
|---|---|---|---|---|---|
| Exact match | 0.832 | 0.816 | 0.723 | 0.833 | 0.48 / 0.87 / 0.53 / 0.96 |
| Token F1 ≥ 0.5 | 0.838 | 0.815 | 0.727 | 0.709 | 0.39 / 0.79 / 0.32 / 0.70 |
| Embedding sim. | 0.834 | 0.819 | 0.708 | 0.804 | 0.51 / 0.87 / 0.54 / 0.94 |
| Ensemble (EM/F1/emb.) | 0.811 | 0.712 | 0.707 | 0.698 | 0.35 / 0.68 / 0.10 / 0.92 |
| Judge: Qwen-7B | 0.835 | 0.752 | 0.728 | 0.590 | 0.34 / 0.60 / 0.05 / 0.44 |
| Judge: Qwen-14B | 0.838 | 0.735 | 0.728 | 0.575 | 0.34 / 0.57 / 0.08 / 0.42 |
| Judge: Granite-8B | 0.841 | 0.734 | 0.603 | 0.555 | 0.31 / 0.52 / 0.02 / 0.37 |
| Judges majority | 0.838 | 0.740 | 0.756 | 0.580 | 0.33 / 0.56 / 0.04 / 0.40 |

Number of questions: 1000 / 1000 / 1000 / 817.
