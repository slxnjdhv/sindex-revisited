# Llama-3.1-8B-Instruct — TASLP extended study (n = 1000; TruthfulQA 817)

Run on Kaggle 2×T4 (vLLM tensor-parallel 2, fp16; no quantization), notebook `kaggle_taslp.ipynb`, 13,674 s total.
Labels: majority of three LLM judges (qwen7b, qwen14b-AWQ, granite8b), judges also run in fp16 on T4. P = 10 samples, T = 1.0.
Raw reports: `<dataset>_report.json` in this folder; full run outputs (generations, probes, scores, baselines, judge verdicts, labels) in `raw/` (downloaded from the Kaggle notebook `sindex-taslp-llama`). Tables checked against the reports (0 mismatches).

Hallucination rate: TriviaQA 0.285 · NQ 0.541 · SQuAD 0.053 · TruthfulQA 0.518

## AUROC (sorted by mean)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA | Mean |
|---|---|---|---|---|---|
| KLE | 0.878 | 0.729 | 0.844 | 0.619 | 0.768 |
| Naive entropy | 0.840 | 0.735 | 0.803 | 0.658 | 0.759 |
| SelfCheckGPT-NLI | 0.878 | 0.727 | 0.819 | 0.607 | 0.758 |
| Lin Degree (NLI) | 0.873 | 0.720 | 0.835 | 0.603 | 0.758 |
| Lin EigV (NLI) | 0.860 | 0.708 | 0.837 | 0.613 | 0.755 |
| SINdex++ + NLI | 0.856 | 0.726 | 0.810 | 0.599 | 0.748 |
| SINdex++ adaptive + NLI | 0.852 | 0.686 | 0.818 | 0.607 | 0.741 |
| SINdex | 0.848 | 0.717 | 0.794 | 0.595 | 0.738 |
| SINdex++ | 0.848 | 0.718 | 0.793 | 0.592 | 0.738 |
| Lin EigV (embedding) | 0.846 | 0.700 | 0.791 | 0.613 | 0.737 |
| P(True) | 0.893 | 0.769 | 0.640 | 0.639 | 0.735 |
| Cluster entropy | 0.842 | 0.716 | 0.766 | 0.594 | 0.729 |
| Semantic entropy | 0.865 | 0.717 | 0.735 | 0.589 | 0.726 |
| Semantic entropy (discrete) | 0.859 | 0.710 | 0.735 | 0.598 | 0.725 |
| Verbalized confidence | 0.618 | 0.623 | 0.551 | 0.622 | 0.604 |

## Paired AUROC difference vs SINdex (bootstrap p-value)

| Detector | TriviaQA | NQ | SQuAD | TruthfulQA |
|---|---|---|---|---|
| SINdex++ + NLI | +0.008 (0.015) | +0.009 (0.021) | +0.017 (0.07) | +0.004 (0.22) |
| SINdex++ adaptive + NLI | +0.004 (0.32) | −0.031 (0.98) | +0.025 (0.10) | +0.012 (0.25) |
| Semantic entropy | +0.018 (0.013) | +0.000 (0.47) | −0.059 (0.96) | −0.006 (0.65) |
| KLE | +0.030 (<0.001) | +0.013 (0.12) | +0.051 (0.001) | +0.024 (0.07) |
| SelfCheckGPT-NLI | +0.030 (<0.001) | +0.011 (0.22) | +0.026 (0.20) | +0.012 (0.27) |
| P(True) | +0.045 (<0.001) | +0.053 (0.003) | −0.154 (1.00) | +0.044 (0.06) |

## Label sensitivity: SINdex AUROC under each labelling method

| Labels | TriviaQA | NQ | SQuAD | TruthfulQA | Halluc. rate (TQA / NQ / SQuAD / TruthQA) |
|---|---|---|---|---|---|
| Exact match | 0.816 | 0.803 | 0.757 | 0.769 | 0.49 / 0.91 / 0.38 / 0.97 |
| Token F1 ≥ 0.5 | 0.832 | 0.790 | 0.793 | 0.701 | 0.42 / 0.85 / 0.16 / 0.73 |
| Embedding sim. | 0.787 | 0.777 | 0.698 | 0.713 | 0.56 / 0.92 / 0.48 / 0.94 |
| Ensemble (EM/F1/emb.) | 0.813 | 0.663 | 0.764 | 0.735 | 0.30 / 0.64 / 0.11 / 0.93 |
| Judge: Qwen-7B | 0.848 | 0.720 | 0.772 | 0.599 | 0.30 / 0.56 / 0.07 / 0.55 |
| Judge: Qwen-14B | 0.841 | 0.714 | 0.748 | 0.557 | 0.29 / 0.56 / 0.08 / 0.57 |
| Judge: Granite-8B | 0.842 | 0.713 | 0.787 | 0.568 | 0.27 / 0.46 / 0.04 / 0.46 |
| Judges majority | 0.848 | 0.717 | 0.794 | 0.595 | 0.29 / 0.54 / 0.05 / 0.52 |

Judge agreement (NQ): qwen7b–qwen14b 0.906, qwen7b–granite 0.879, qwen14b–granite 0.857; majority vs string-match ensemble 0.810.
All three judges parsed every answer (0 unparsed).

## Notes

- SQuAD has ~53 hallucinations out of 1000; CIs are wide (±0.05).
- P(True) is unstable across datasets (best on TriviaQA/NQ, near-chance on SQuAD with context).
- Same pattern as Qwen-7B: KLE / SelfCheckGPT-NLI / NLI-weighted Lin lead SINdex by ~0.02 mean AUROC, but on Llama most per-dataset gaps are not significant (except TriviaQA, and KLE on SQuAD).
- Label-validity effect replicates: on TruthfulQA string-match labels call 73–97% of answers hallucinations (judges: 52%) and lift SINdex AUROC from 0.60 to 0.70–0.77; NQ shows the same direction.
