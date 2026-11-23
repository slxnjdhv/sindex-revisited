"""Baselines that query the generating model again (need the model, not just samples).

* P(True) (Kadavath et al., 2022): show the question, the sampled answers as
  "brainstormed ideas" and the most-likely answer; read the probability of the
  option "A) True" from the next-token distribution. Gray-box (needs log-probs).
  Score = 1 - P(True).
* Verbalized confidence (Tian et al., 2023 style): ask the model for a 0-100
  confidence that its answer is correct. Black-box. Score = 1 - conf/100.

Writes <run>/probes.jsonl: {"id", "p_true", "verbal_conf"} (scores, higher = more
likely hallucination). Resumable.

    python -m hallu.probe --config runs/<run>/config.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

PTRUE_TEMPLATE = (
    "Question: {question}\n"
    "Here are some brainstormed ideas:\n{ideas}\n"
    "Possible answer: {answer}\n"
    "Is the possible answer:\n A) True\n B) False\n"
    "Reply with the letter only.\nThe possible answer is:"
)

VERBAL_TEMPLATE = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n"
    "How confident are you that the proposed answer is correct? "
    "Reply with a single number from 0 to 100 and nothing else."
)


def ptrue_prompt(question: str, samples: List[str], answer: str) -> str:
    ideas = "\n".join(f"- {s}" for s in dict.fromkeys(s for s in samples if s.strip()))
    return PTRUE_TEMPLATE.format(question=question, ideas=ideas or "- (none)", answer=answer)


def verbal_prompt(question: str, answer: str) -> str:
    return VERBAL_TEMPLATE.format(question=question, answer=answer)


def p_true_from_logprobs(top: Dict[str, float]) -> Optional[float]:
    """top: token string -> logprob for the first generated token.
    Sums mass on tokens that read as A / B; returns P(A) / (P(A) + P(B))."""
    pa = pb = 0.0
    for tok, lp in top.items():
        t = tok.strip().strip("()").upper()
        if t in ("A", "A)", "TRUE"):
            pa += math.exp(lp)
        elif t in ("B", "B)", "FALSE"):
            pb += math.exp(lp)
    if pa + pb == 0:
        return None
    return pa / (pa + pb)


def parse_confidence(text: str) -> Optional[float]:
    m = re.search(r"(\d{1,3}(?:\.\d+)?)\s*%?", text)
    if not m:
        return None
    v = float(m.group(1))
    return v / 100.0 if 0 <= v <= 100 else None


def run_probes(cfg: Dict, batch_size: int = 64) -> None:
    from .generate import VLLMGenerator
    from .pipeline import out_dir, read_jsonl

    d = out_dir(cfg)
    recs = read_jsonl(d / "generations.jsonl")
    out_path = d / "probes.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [r for r in recs if r["id"] not in done]
    print(f"[probe] {len(done)} cached, {len(todo)} to do -> {out_path}")
    if not todo:
        return
    g = cfg["generation"]
    gen = VLLMGenerator(g["model"], use_chat_template=g.get("chat_template", True),
                        gpu_memory_utilization=g.get("gpu_memory_utilization", 0.85),
                        max_model_len=g.get("max_model_len", 4096), quantization=g.get("quantization"),
                        dtype=g.get("dtype", "auto"))
    with open(out_path, "a") as f:
        for s in range(0, len(todo), batch_size):
            chunk = todo[s:s + batch_size]
            pt = gen.first_token_logprobs(
                [ptrue_prompt(r["question"], [x["text"] for x in r["samples"]], r["most_likely"]["text"])
                 for r in chunk], k=20)
            vb = gen.complete_batch([verbal_prompt(r["question"], r["most_likely"]["text"]) for r in chunk],
                                    max_new_tokens=8)
            for r, top, v in zip(chunk, pt, vb):
                p = p_true_from_logprobs(top)
                c = parse_confidence(v)
                f.write(json.dumps({"id": r["id"],
                                    "p_true": None if p is None else 1.0 - p,
                                    "verbal_conf": None if c is None else 1.0 - c,
                                    "verbal_raw": v.strip()[:40]}) + "\n")
            f.flush()
            print(f"[probe] {min(s + batch_size, len(todo))}/{len(todo)}", flush=True)


def main(argv=None):
    from .pipeline import load_cfg

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    run_probes(load_cfg(a.config))


if __name__ == "__main__":
    main()
