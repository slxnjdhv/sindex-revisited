# Qwen2.5-7B-Instruct — TASLP extended study (n = 1000; TruthfulQA 817)

Labels: majority of three LLM judges (qwen7b, qwen14b-AWQ, granite8b). P = 10 samples, T = 1.0.
Raw reports: `<dataset>_report.json` in this folder (copied from Drive `MyDrive/sindex_taslp`).

Hallucination rate: TriviaQA 0.444 · NQ 0.625 · SQuAD 0.049 · TruthfulQA 0.421

## AUROC (sorted by mean)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA | Mean |
|---|---|---|---|---|---|
| SelfCheckGPT-NLI | 0.869 | 0.820 | 0.720 | 0.630 | 0.760 |
| KLE | 0.868 | 0.825 | 0.719 | 0.623 | 0.759 |
| Lin EigV (NLI) | 0.861 | 0.819 | 0.716 | 0.629 | 0.757 |
| P(True) | 0.883 | 0.806 | 0.680 | 0.650 | 0.755 |
| Lin Degree (NLI) | 0.865 | 0.817 | 0.717 | 0.604 | 0.751 |
| SINdex++ adaptive + NLI | 0.860 | 0.813 | 0.678 | 0.632 | 0.746 |
| SINdex++ + NLI | 0.856 | 0.809 | 0.678 | 0.583 | 0.732 |
| SINdex | 0.848 | 0.782 | 0.679 | 0.573 | 0.720 |
| SINdex++ | 0.848 | 0.782 | 0.679 | 0.571 | 0.720 |
| Lin EigV (embedding) | 0.838 | 0.774 | 0.672 | 0.593 | 0.720 |
| Semantic entropy (discrete) | 0.860 | 0.814 | 0.577 | 0.610 | 0.715 |
| Semantic entropy | 0.859 | 0.813 | 0.577 | 0.602 | 0.713 |
| Cluster entropy | 0.842 | 0.777 | 0.627 | 0.578 | 0.706 |
| Naive entropy | 0.827 | 0.749 | 0.636 | 0.577 | 0.697 |
| Verbalized confidence | 0.803 | 0.678 | 0.590 | 0.629 | 0.675 |

## Paired AUROC difference vs SINdex (bootstrap p-value)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA |
|---|---|---|---|---|
| SINdex++ + NLI | +0.009 (0.002) | +0.027 (<0.001) | −0.001 (0.59) | +0.011 (0.08) |
| SINdex++ adaptive + NLI | +0.013 (0.004) | +0.031 (0.002) | −0.001 (0.57) | +0.060 (<0.001) |
| Semantic entropy | +0.012 (0.04) | +0.031 (0.003) | −0.102 (0.99) | +0.029 (0.06) |
| KLE | +0.020 (<0.001) | +0.043 (<0.001) | +0.040 (0.03) | +0.050 (0.001) |
| SelfCheckGPT-NLI | +0.022 (<0.001) | +0.038 (0.001) | +0.041 (0.11) | +0.057 (0.001) |
| P(True) | +0.036 (0.001) | +0.024 (0.07) | +0.001 (0.50) | +0.078 (0.002) |

## Label sensitivity: SINdex AUROC under each labelling method

| Labels | TriviaQA | NQ | SQuAD | TruthfulQA | Halluc. rate (TQA / NQ / SQuAD / TruthQA) |
|---|---|---|---|---|---|
| Exact match | 0.823 | 0.886 | 0.678 | 0.752 | 0.72 / 0.97 / 0.67 / 0.97 |
| Token F1 ≥ 0.5 | 0.810 | 0.818 | 0.658 | 0.694 | 0.61 / 0.93 / 0.42 / 0.72 |
| Embedding sim. | 0.817 | 0.891 | 0.671 | 0.761 | 0.74 / 0.97 / 0.69 / 0.93 |
| Ensemble (EM/F1/emb.) | 0.804 | 0.724 | 0.708 | 0.691 | 0.44 / 0.73 / 0.09 / 0.91 |
| Judge: Qwen-7B | 0.849 | 0.776 | 0.657 | 0.598 | 0.45 / 0.64 / 0.06 / 0.47 |
| Judge: Qwen-14B | 0.843 | 0.784 | 0.627 | 0.583 | 0.46 / 0.64 / 0.09 / 0.46 |
| Judge: Granite-8B | 0.844 | 0.764 | 0.665 | 0.554 | 0.42 / 0.58 / 0.03 / 0.38 |
| Judges majority | 0.848 | 0.782 | 0.679 | 0.573 | 0.44 / 0.62 / 0.05 / 0.42 |

## Notes

- SQuAD (with context) has only ~49 hallucinations out of 1000, so its confidence intervals are wide; treat SQuAD differences with caution.
- On TruthfulQA, string-matching labels mark 72–97% of answers as hallucinations, while the judges mark about 42%. String-match labels inflate SINdex's AUROC there (0.75 vs 0.57), which supports the evaluation-validity framing.
- Llama-3.1-8B runs are pending: Colab has had no free L4 since 16:06 UTC on 23 Nov.
