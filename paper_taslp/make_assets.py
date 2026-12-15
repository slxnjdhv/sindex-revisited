"""Tables and figures for the TASLP manuscript, generated from the committed run reports.

    cd sindex_research && python3 paper_taslp/make_assets.py

Inputs : results_taslp/<model>/<dataset>_report.json   (AUROC, bootstrap CIs, paired tests)
         results_taslp/<model>/raw/<run>/labels.jsonl   (per-item labels, for judge agreement)
Outputs: paper_taslp/tables/*.tex  (booktabs, \\input into an IEEEtran journal paper)
         paper_taslp/figures/*.pdf (vector, Type-42 fonts) + *.png previews
         paper_taslp/numbers.json  (every scalar quoted in the text)

Main labels: majority vote of three LLM judges (Qwen2.5-7B, Qwen2.5-14B-AWQ, Granite-3.1-8B).
Palette: validated categorical slots 1-3 (blue #2a78d6, orange #eb6834, aqua #1baf7a), one per
generator, always paired with a distinct marker so figures survive greyscale printing.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_taslp"
OUT = ROOT / "paper_taslp"
TAB, FIG = OUT / "tables", OUT / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

MODELS = [("qwen7b", "Qwen2.5-7B", "Qwen2.5-7B-Instruct"),
          ("llama8b", "Llama-3.1-8B", "Meta-Llama-3.1-8B-Instruct"),
          ("qwen32b", "Qwen2.5-32B", "Qwen2.5-32B-Instruct-AWQ")]
DATASETS = [("triviaqa", "TriviaQA"), ("nq", "NQ"), ("squad", "SQuAD"), ("truthfulqa", "TruthfulQA")]
MAIN = "judges_majority"

# (report key, LaTeX name, short name for figures, group)
DETECTORS = [
    ("sindex", "SINdex~\\cite{abdaljalil2026sindex}", "SINdex", "ours"),
    ("sindex_pp", "SINdex++", "SINdex++", "ours"),
    ("nli:sindex_pp", "SINdex++ + NLI", "SINdex++ + NLI", "ours"),
    ("adaptive_nli:sindex_pp", "SINdex++ + adaptive + NLI", "SINdex++ + adaptive + NLI", "ours"),
    ("cluster_entropy", "Cluster entropy", "Cluster entropy", "sample"),
    ("se_discrete", "Semantic entropy (discrete)~\\cite{farquhar2024detecting}", "Semantic entropy (discrete)", "sample"),
    ("kle", "KLE~\\cite{nikitin2024kernel}", "KLE", "sample"),
    ("selfcheck_nli", "SelfCheckGPT-NLI~\\cite{manakul2023selfcheckgpt}", "SelfCheckGPT-NLI", "sample"),
    ("lin_eigv", "EigV (embedding)~\\cite{lin2024generating}", "EigV (embedding)", "sample"),
    ("lin_eigv_nli", "EigV (NLI)~\\cite{lin2024generating}", "EigV (NLI)", "sample"),
    ("lin_degree_nli", "Degree (NLI)~\\cite{lin2024generating}", "Degree (NLI)", "sample"),
    ("se", "Semantic entropy~\\cite{kuhn2023semantic}", "Semantic entropy", "gray"),
    ("naive_entropy", "Predictive entropy", "Predictive entropy", "gray"),
    ("p_true", "P(True)~\\cite{kadavath2022language}", "P(True)", "self"),
    ("verbal_conf", "Verbalized confidence", "Verbalized confidence", "self"),
]
GROUPS = [("ours", "SINdex family (black-box, sampling)"),
          ("sample", "Other sampling-based baselines (black-box)"),
          ("gray", "Likelihood-based (gray-box)"),
          ("self", "Self-evaluation (re-query the generator)")]
LABELS = [("em", "Exact match"), ("f1", "Token F1 $\\geq$ 0.5"), ("embedding", "Embedding cos $>$ 0.95"),
          ("ensemble", "EM / contains ensemble"), ("judge_qwen7b", "Judge: Qwen2.5-7B"),
          ("judge_qwen14b", "Judge: Qwen2.5-14B"), ("judge_granite8b", "Judge: Granite-3.1-8B"),
          (MAIN, "Judges, majority (main)")]
JUDGES = [("judge_qwen7b", "Qwen2.5-7B"), ("judge_qwen14b", "Qwen2.5-14B"), ("judge_granite8b", "Granite-3.1-8B")]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e2e1dc"
MCOL = {"qwen7b": BLUE, "llama8b": ORANGE, "qwen32b": AQUA}
MMARK = {"qwen7b": "o", "llama8b": "s", "qwen32b": "^"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans", "axes.titlesize": 8})

REP = {(m, d): json.load(open(RES / m / f"{d}_report.json")) for m, _, _ in MODELS for d, _ in DATASETS}
N: dict = {}


def res(m, d, lab=MAIN):
    return REP[(m, d)]["results"][lab]


def auc(m, d, key, lab=MAIN):
    return res(m, d, lab)["scores"][key]["auroc"]


def labels(m, tag, d):
    p = RES / m / "raw" / f"{tag}_{d}_n1000_P10" / "labels.jsonl"
    rows, seen = [], set()
    for line in open(p):
        r = json.loads(line)
        if r["id"] not in seen:
            seen.add(r["id"])
            rows.append(r)
    return rows


def f3(x):
    return f"{x:.3f}"


def sg(x):
    """Signed difference in AUROC points (x100), one decimal, no negative zero."""
    x = round(100 * float(x), 1) + 0.0
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.1f}"


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def write(name, text):
    (TAB / name).write_text(text.strip() + "\n")


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.03, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- tables
def tab_setup():
    head = "Qwen-7B & Llama-8B & Qwen-32B"
    rows = []
    for d, dn in DATASETS:
        n = REP[(MODELS[0][0], d)]["n_questions"]
        rates = [res(m, d)["hallucination_rate"] for m, _, _ in MODELS]
        rows.append(f"{dn} & {n:,}".replace(",", "{,}") + " & " + " & ".join(f"{100 * r:.1f}" for r in rates) + " \\\\")
        for (m, _, _), r in zip(MODELS, rates):
            N[f"rate_{m}_{d}"] = round(100 * r, 1)
    write("tab_setup.tex", f"""
\\begin{{table}}[t]\\centering
\\caption{{Datasets and hallucination rates (\\%) of each generator's most likely answer, labelled by the majority of three LLM judges. $P{{=}}10$ samples per question at $T{{=}}1$.}}
\\label{{tab:setup}}\\small
\\begin{{tabular}}{{lrrrr}}\\toprule
 & & \\multicolumn{{3}}{{c}}{{Hallucination rate (\\%)}}\\\\\\cmidrule(lr){{3-5}}
Dataset & $n$ & {head}\\\\\\midrule
{chr(10).join(rows)}
\\bottomrule\\end{{tabular}}\\end{{table}}
""")


def tab_main():
    cols = [(m, d) for m, _, _ in MODELS for d, _ in DATASETS]
    A = {k: [auc(m, d, k) for m, d in cols] for k, *_ in DETECTORS}
    best = [max(A[k][j] for k, *_ in DETECTORS) for j in range(len(cols))]
    means = {k: float(np.mean(v)) for k, v in A.items()}
    best_mean = max(means.values())
    sig = {}
    for k, *_ in DETECTORS:
        for j, (m, d) in enumerate(cols):
            pv = res(m, d)["paired_vs_sindex"].get(k)
            sig[(k, j)] = pv is not None and pv["p_value"] < 0.05 and pv["delta"] > 0
    lines = []
    for g, gname in GROUPS:
        lines.append(f"\\multicolumn{{14}}{{l}}{{\\emph{{{gname}}}}}\\\\")
        for k, name, _, grp in DETECTORS:
            if grp != g:
                continue
            cells = []
            for j, v in enumerate(A[k]):
                s = f3(v)
                if abs(v - best[j]) < 5e-4:
                    s = f"\\textbf{{{s}}}"
                if sig[(k, j)]:
                    s += "$^{\\dagger}$"
                cells.append(s)
            mean = f3(means[k])
            if abs(means[k] - best_mean) < 5e-4:
                mean = f"\\textbf{{{mean}}}"
            lines.append(f"{name} & " + " & ".join(cells) + f" & {mean}\\\\")
        lines.append("\\midrule" if g != GROUPS[-1][0] else "")
    mhead = " & ".join(f"\\multicolumn{{4}}{{c}}{{{mn}}}" for _, mn, _ in MODELS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(3))
    dhead = " & ".join(["TQA", "NQ", "SQuAD", "TfQA"] * 3)
    write("tab_main.tex", f"""
\\begin{{table*}}[t]\\centering
\\caption{{AUROC for hallucination detection (labels: majority of three LLM judges). TQA = TriviaQA, TfQA = TruthfulQA; $n{{=}}1000$ per dataset (TruthfulQA: 817). Mean is over the 12 columns. Bold: best in column. $^{{\\dagger}}$: higher than SINdex, one-sided paired bootstrap $p<0.05$ (2{{,}}000 resamples; not computed for Degree (NLI)). Semantic entropy and predictive entropy need token log-probabilities; P(True) re-queries the generator.}}
\\label{{tab:main}}\\footnotesize\\setlength{{\\tabcolsep}}{{2.9pt}}
\\begin{{tabular}}{{l*{{12}}{{c}}c}}\\toprule
 & {mhead} & \\\\
{cm}
Detector & {dhead} & Mean\\\\\\midrule
{chr(10).join(l for l in lines if l)}
\\bottomrule\\end{{tabular}}\\end{{table*}}
""")
    for k, *_ in DETECTORS:
        N[f"mean_auroc_{k}"] = round(means[k], 3)
        for m, _, _ in MODELS:
            N[f"mean_auroc_{k}_{m}"] = round(float(np.mean([auc(m, d, k) for d, _ in DATASETS])), 3)
    N["n_sig_over_sindex"] = {k: int(sum(sig[(k, j)] for j in range(len(cols)))) for k, *_ in DETECTORS if k != "sindex"}
    return A


PAIRED = [("nli:sindex_pp", "SINdex++ + NLI"), ("adaptive_nli:sindex_pp", "SINdex++ + adaptive + NLI"),
          ("kle", "KLE"), ("selfcheck_nli", "SelfCheckGPT-NLI"), ("se", "Semantic entropy"), ("p_true", "P(True)")]


def tab_paired():
    rows = []
    for k, name in PAIRED:
        cells, ds = [], []
        for m, _, _ in MODELS:
            for d, _ in DATASETS:
                pv = res(m, d)["paired_vs_sindex"][k]
                s = sg(pv["delta"])
                if pv["p_value"] < 0.05 and pv["delta"] > 0:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
                ds.append(pv["delta"])
        wins = sum(res(m, d)["paired_vs_sindex"][k]["p_value"] < 0.05 for m, _, _ in MODELS for d, _ in DATASETS)
        rows.append(f"{name} & " + " & ".join(cells) + f" & {sg(np.mean(ds))} & {wins}/12\\\\")
        N[f"delta_mean_{k}"] = round(float(np.mean(ds)), 3)
        N[f"delta_wins_{k}"] = int(wins)
    mhead = " & ".join(f"\\multicolumn{{4}}{{c}}{{{mn}}}" for _, mn, _ in MODELS)
    cm = "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(3))
    dhead = " & ".join(["TQA", "NQ", "SQuAD", "TfQA"] * 3)
    write("tab_paired.tex", f"""
\\begin{{table*}}[t]\\centering
\\caption{{Paired AUROC difference against SINdex on the same questions, in AUROC points ($\\times 100$; labels: judges majority). Bold: significantly higher than SINdex (one-sided paired bootstrap, $p<0.05$, 2{{,}}000 resamples). Wins: columns with $p<0.05$.}}
\\label{{tab:paired}}\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{l*{{12}}{{c}}cc}}\\toprule
 & {mhead} & & \\\\
{cm}
Detector & {dhead} & Mean & Wins\\\\\\midrule
{chr(10).join(rows)}
\\bottomrule\\end{{tabular}}\\end{{table*}}
""")


def kendall(a, b):
    n, s = len(a), 0
    for i, j in combinations(range(n), 2):
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def tab_labels():
    keys = [k for k, *_ in DETECTORS]
    rows = []
    for lab, lname in LABELS:
        rate = [float(np.mean([res(m, d, lab)["hallucination_rate"] for m, _, _ in MODELS])) for d, _ in DATASETS]
        sin = [float(np.mean([auc(m, d, "sindex", lab) for m, _, _ in MODELS])) for d, _ in DATASETS]
        taus = [kendall([auc(m, d, k, lab) for k in keys], [auc(m, d, k, MAIN) for k in keys])
                for m, _, _ in MODELS for d, _ in DATASETS]
        tau = float(np.mean(taus))
        rows.append(f"{lname} & " + " & ".join(f"{100 * r:.0f}" for r in rate) + " & "
                    + " & ".join(f3(s) for s in sin) + f" & {tau:.2f}\\\\")
        N[f"labels_{lab}"] = {"rate_pct": [round(100 * r, 1) for r in rate], "sindex_auroc": [round(s, 3) for s in sin],
                              "kendall_tau_vs_main": round(tau, 2)}
        if lab == "embedding":
            rows.append("\\midrule")
    dh = " & ".join(["TQA", "NQ", "SQuAD", "TfQA"] * 2)
    write("tab_labels.tex", f"""
\\begin{{table*}}[t]\\centering
\\caption{{Effect of the correctness labels. For each labelling method: hallucination rate (\\%) and SINdex AUROC, both averaged over the three generators; and Kendall's $\\tau$ between the ranking of the 15 detectors under that method and under the main labels (mean over the 12 model--dataset runs). String-matching rules (top) overstate hallucination rates, most of all on the sentence-length TruthfulQA answers, and change which detector looks best.}}
\\label{{tab:labels}}\\footnotesize\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{tabular}}{{l*{{8}}{{c}}c}}\\toprule
 & \\multicolumn{{4}}{{c}}{{Hallucination rate (\\%)}} & \\multicolumn{{4}}{{c}}{{SINdex AUROC}} & Ranking\\\\
\\cmidrule(lr){{2-5}}\\cmidrule(lr){{6-9}}
Labels & {dh} & $\\tau$\\\\\\midrule
{chr(10).join(rows)}
\\bottomrule\\end{{tabular}}\\end{{table*}}
""")


def tab_judges():
    pool = {j: [] for j, _ in JUDGES}
    pool[MAIN], pool["ensemble"] = [], []
    for m, _, tag in MODELS:
        for d, _ in DATASETS:
            for r in labels(m, tag, d):
                if all(r.get(c) is not None for c in pool):
                    for c in pool:
                        pool[c].append(int(r[c]))
    n = len(pool[MAIN])
    cols = [("judge_qwen7b", "Qwen-7B judge"), ("judge_qwen14b", "Qwen-14B judge"), ("judge_granite8b", "Granite judge"), (MAIN, "Majority"), ("ensemble", "EM/contains")]
    rows = []
    for a, an in cols:
        cells = []
        for b, _ in cols:
            if a == b:
                cells.append("--")
            else:
                agree = np.mean(np.array(pool[a]) == np.array(pool[b]))
                cells.append(f"{kappa(pool[a], pool[b]):.2f}")
        rows.append(f"{an} & " + " & ".join(cells) + f" & {100 * np.mean(pool[a]):.1f}\\\\")
    N["judge_kappa"] = {f"{a}|{b}": round(kappa(pool[a], pool[b]), 3) for (a, _), (b, _) in combinations(cols, 2)}
    N["judge_items"] = n
    n_fmt = f"{n:,}".replace(",", "{,}")
    write("tab_judges.tex", f"""
\\begin{{table}}[t]\\centering
\\caption{{Agreement between label sources, pooled over all {n_fmt} answers (3 generators $\\times$ 4 datasets): Cohen's $\\kappa$. Last column: share labelled as hallucination.}}
\\label{{tab:judges}}\\footnotesize\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{lcccccc}}\\toprule
 & Q-7B & Q-14B & Gran. & Maj. & EM/c. & Hall.\\,\\%\\\\\\midrule
{chr(10).join(rows)}
\\bottomrule\\end{{tabular}}\\end{{table}}
""")


# ----------------------------------------------------------------------------- figures
def legend_handles():
    return [Line2D([], [], marker=MMARK[m], color=MCOL[m], ls="", ms=5, mec="white", mew=0.8, label=mn)
            for m, mn, _ in MODELS]


def fig_mean_auroc(A):
    order = sorted(DETECTORS, key=lambda r: np.mean(A[r[0]]))
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    for y, (k, _, short, grp) in enumerate(order):
        per = [np.mean([auc(m, d, k) for d, _ in DATASETS]) for m, _, _ in MODELS]
        ax.plot([min(per), max(per)], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        for (m, _, _), v in zip(MODELS, per):
            ax.scatter(v, y, marker=MMARK[m], s=26, color=MCOL[m], edgecolor="white", lw=0.8, zorder=3)
        ax.scatter(np.mean(per), y, marker="|", s=60, color=INK, lw=1.4, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([r[2] for r in order], fontsize=7)
    for t, r in zip(ax.get_yticklabels(), order):
        if r[3] == "ours":
            t.set_fontweight("bold")
            t.set_color(INK)
    ax.set_xlabel("Mean AUROC over the four datasets")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    h = legend_handles() + [Line2D([], [], marker="|", color=INK, ls="", ms=7, mew=1.4, label="Mean of 3")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=4, frameon=False, fontsize=6.5,
              handletextpad=0.2, columnspacing=0.9)
    save(fig, "fig_mean_auroc")


def fig_delta():
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.5), sharey=True)
    show = [("adaptive_nli:sindex_pp", "SINdex++ adaptive+NLI"), ("kle", "KLE"),
            ("selfcheck_nli", "SelfCheckGPT-NLI"), ("p_true", "P(True)")]
    ylab, y = [], 0
    pos = {}
    for d, dn in DATASETS:
        for m, mn, _ in MODELS:
            pos[(m, d)] = y
            y -= 1
        y -= 0.6
    ticks = [np.mean([pos[(m, d)] for m, _, _ in MODELS]) for d, _ in DATASETS]
    for ax, (k, name) in zip(axes, show):
        ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
        for (m, d), yy in pos.items():
            pv = res(m, d)["paired_vs_sindex"][k]
            ax.plot([pv["lo"], pv["hi"]], [yy, yy], color=MCOL[m], lw=1.6, solid_capstyle="round", zorder=2)
            ax.scatter(pv["delta"], yy, marker=MMARK[m], s=22, color=MCOL[m], edgecolor="white", lw=0.7, zorder=3)
        ax.set_title(name, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([dn for _, dn in DATASETS], fontsize=7)
    lo = min(res(m, d)["paired_vs_sindex"]["p_true"]["lo"] for m, _, _ in MODELS for d, _ in DATASETS)
    axes[-1].set_xlim(lo - 0.02, None)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False,
               fontsize=7)
    fig.supxlabel("ΔAUROC against SINdex (paired bootstrap 95% CI; P(True) on its own scale)", fontsize=8, color=INK)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_delta")


def fig_label_rates():
    show = [("em", "Exact match"), ("f1", "Token F1 ≥ 0.5"), ("embedding", "Embedding cos > 0.95"),
            ("ensemble", "EM/contains ensemble"), (MAIN, "Judges, majority")]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True)
    for ax, (d, dn) in zip(axes, DATASETS):
        for y, (lab, _) in enumerate(reversed(show)):
            vals = [100 * res(m, d, lab)["hallucination_rate"] for m, _, _ in MODELS]
            ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1)
            for (m, _, _), v in zip(MODELS, vals):
                ax.scatter(v, y, marker=MMARK[m], s=22, color=MCOL[m], edgecolor="white", lw=0.7, zorder=3)
        ax.set_title(dn, loc="left", color=INK)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 50, 100])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(show)))
    axes[0].set_yticklabels([n for _, n in reversed(show)], fontsize=7)
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False,
               fontsize=7)
    fig.supxlabel("Hallucination rate of the most likely answer (%)", fontsize=8, color=INK)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_label_rates")


if __name__ == "__main__":
    tab_setup()
    A = tab_main()
    tab_paired()
    tab_labels()
    tab_judges()
    fig_mean_auroc(A)
    fig_delta()
    fig_label_rates()
    (OUT / "numbers.json").write_text(json.dumps(N, indent=1))
    print("tables :", sorted(p.name for p in TAB.glob("*.tex")))
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
