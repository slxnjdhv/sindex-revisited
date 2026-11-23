"""Strong sampling-based baselines that need an NLI model.

All scores: higher = more likely hallucination.

* Semantic entropy (Farquhar et al., Nature 2024): bidirectional-entailment
  clustering of the samples, then
    - discrete SE  : entropy of cluster frequencies (black-box)
    - SE           : entropy of cluster probabilities from sequence
                     log-likelihoods (gray-box, needs token log-probs)
* Kernel Language Entropy, KLE (Nikitin et al., NeurIPS 2024): von Neumann
  entropy of a unit-trace heat kernel on the NLI similarity graph.
* Lin et al. (TMLR 2024) EigV / Degree with NLI entailment weights (their best
  black-box variant), instead of embedding cosine.
* SelfCheckGPT-NLI (Manakul et al., EMNLP 2023): mean probability that a
  sample contradicts the most-likely answer.

The NLI model is called once per question on every ordered sample pair plus
(sample, most-likely) pairs; the resulting probability tensor can be cached so
the scores can be recomputed cheaply.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .scores import entropy, lin_degree, lin_eigv

DEFAULT_NLI = "microsoft/deberta-large-mnli"  # model used by Farquhar et al.


class NLIModel:
    """Batched NLI: returns probs[..., (contradiction, neutral, entailment)]."""

    def __init__(self, model_name: str = DEFAULT_NLI, device: Optional[str] = None, batch_size: int = 64,
                 max_length: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .generate import pick_device

        self.torch = torch
        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.batch_size = batch_size
        self.max_length = max_length
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.order = [next(i for i, v in id2label.items() if key in v)
                      for key in ("contra", "neutral", "entail")]

    def __call__(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out = []
        for s in range(0, len(premises), self.batch_size):
            enc = self.tok(list(premises[s:s + self.batch_size]), list(hypotheses[s:s + self.batch_size]),
                           return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_length).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1)[:, self.order].cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0, 3))


def with_question(question: str, answers: Sequence[str]) -> List[str]:
    """Farquhar et al. condition NLI on the question: 'q a'."""
    return [f"{question} {a}".strip() for a in answers]


def nli_tensors(nli, question: str, samples: Sequence[str], most_likely: str) -> Dict[str, np.ndarray]:
    """pair[i, j] = probs(premise=sample_i, hypothesis=sample_j); ml[i] = probs(sample_i, most_likely)."""
    m = len(samples)
    txt = with_question(question, samples)
    ml_txt = with_question(question, [most_likely])[0]
    prem, hyp, idx = [], [], []
    for i in range(m):
        for j in range(m):
            if i != j:
                prem.append(txt[i]); hyp.append(txt[j]); idx.append((i, j))
    for i in range(m):
        prem.append(txt[i]); hyp.append(ml_txt)
    probs = nli(prem, hyp) if prem else np.zeros((0, 3))
    pair = np.zeros((m, m, 3))
    pair[np.arange(m), np.arange(m), 2] = 1.0  # a sample entails itself
    for k, (i, j) in enumerate(idx):
        pair[i, j] = probs[k]
    ml = probs[len(idx):]
    return {"pair": pair, "ml": ml}


def semantic_ids(pair: np.ndarray, strict: bool = False) -> np.ndarray:
    """Greedy bidirectional-entailment clustering (Farquhar et al. reference code).

    Two answers are equivalent if each entails the other (argmax label). With
    strict=False (their default) they are also equivalent when neither direction
    is a contradiction and they are not both neutral.
    """
    lab = pair.argmax(axis=-1)  # 0 contra, 1 neutral, 2 entail
    m = pair.shape[0]

    def equiv(i, j):
        a, b = lab[i, j], lab[j, i]
        if strict:
            return a == 2 and b == 2
        if a == 0 or b == 0:
            return False
        return not (a == 1 and b == 1)

    ids = -np.ones(m, dtype=int)
    nxt = 0
    for i in range(m):
        if ids[i] >= 0:
            continue
        ids[i] = nxt
        for j in range(i + 1, m):
            if ids[j] < 0 and equiv(i, j):
                ids[j] = nxt
        nxt += 1
    return ids


def discrete_semantic_entropy(ids: np.ndarray) -> float:
    counts = np.bincount(ids)
    return entropy(counts[counts > 0] / counts.sum())


def semantic_entropy(ids: np.ndarray, logliks: Sequence[float], lengths: Optional[Sequence[int]] = None) -> float:
    """Rao-Blackwellised SE: cluster log-probs from length-normalised sequence log-likelihoods."""
    ll = np.asarray(logliks, dtype=float)
    if ll.size == 0 or np.any(np.isnan(ll)):
        return float("nan")
    if lengths is not None:
        ll = ll / np.maximum(np.asarray(lengths, dtype=float), 1.0)
    from scipy.special import logsumexp

    logp = np.array([logsumexp(ll[ids == k]) for k in np.unique(ids)])
    logp = logp - logsumexp(logp)
    return float(-(np.exp(logp) * logp).sum())


def nli_similarity(pair: np.ndarray) -> np.ndarray:
    """KLE weights: entail = 1, neutral = 0.5, contradiction = 0 (expected value), symmetrised."""
    w = pair[..., 2] + 0.5 * pair[..., 1]
    w = (w + w.T) / 2.0
    np.fill_diagonal(w, 1.0)
    return w


def kle(pair: np.ndarray, t: float = 0.3) -> float:
    """Kernel Language Entropy with a heat kernel on the NLI graph Laplacian."""
    from scipy.linalg import expm

    W = nli_similarity(pair)
    L = np.diag(W.sum(axis=1)) - W
    K = expm(-t * L)
    K = (K + K.T) / 2.0
    K = K / np.trace(K)
    lam = np.clip(np.linalg.eigvalsh(K), 0.0, None)
    lam = lam[lam > 1e-12]
    return float(-(lam * np.log(lam)).sum())


def selfcheck_nli(ml: np.ndarray) -> float:
    """SelfCheckGPT-NLI: mean P(contradiction) normalised over {entail, contradiction}."""
    if ml.size == 0:
        return float("nan")
    c, e = ml[:, 0], ml[:, 2]
    return float(np.mean(c / np.maximum(c + e, 1e-12)))


def nli_baseline_scores(pair: np.ndarray, ml: np.ndarray, logliks=None, lengths=None) -> Dict[str, float]:
    ids = semantic_ids(pair)
    ent = (pair[..., 2] + pair[..., 2].T) / 2.0
    out = {
        "se_discrete": discrete_semantic_entropy(ids),
        "se_strict_discrete": discrete_semantic_entropy(semantic_ids(pair, strict=True)),
        "se_num_clusters": float(ids.max() + 1),
        "kle": kle(pair),
        "lin_eigv_nli": lin_eigv(ent),
        "lin_degree_nli": lin_degree(ent),
        "selfcheck_nli": selfcheck_nli(ml),
    }
    out["se"] = semantic_entropy(ids, logliks, lengths) if logliks is not None else float("nan")
    return out
