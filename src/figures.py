"""Figures for the notebook / ACM report."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .analysis import DOCTOR_LABEL, FIGS
from .personas import PERSONA_ORDER, PERSONAS

PAL = {"single": "#4C72B0", "panel": "#DD8452", "instant": "#8C8C8C", "static": "#55A868",
       "panel-nochallenger": "#C44E52", "panel-nostewardship": "#8172B3"}


def workflow(path=None, paper=False):
    """paper=True: print size for a two-column ACM figure* (fonts are true point sizes)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.7) if paper else (11, 6.2))
    tf, bf, af = (7.5, 6.1, 5.8) if paper else (9.5, 7.6, 7.2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=color, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h - 0.03, title, ha="center", va="top", fontsize=tf, weight="bold")
        ax.text(x + w / 2, y + h - 0.105, body, ha="center", va="top", fontsize=bf, linespacing=1.3)

    box(0.005, 0.60, 0.21, 0.36, "1. Public data", "MedCaseReasoning (CC-BY)\n14.5k PMC case reports\n→ 30 hard cases\n\nDDXPlus (CC-BY)\n1.3M synthetic patients\n→ 49 (1 per pathology)", "#E8F0FA")
    box(0.005, 0.10, 0.21, 0.42, "2. Case structuring", "LLM splits each vignette:\nopening | history facts |\nexam findings | tests\n\nQC: coverage and\ndiagnosis-leak checks\n\nDDXPlus evidence →\nnumbered patient facts", "#E8F0FA")
    box(0.265, 0.55, 0.30, 0.41, "3. Encounter simulator (gemma4-12B)", "Patient agent: answers only from its facts,\nin 1 of 6 personas: cooperative, limited\nEnglish, poor recall, confused,\nanxious-verbose, stoic\n\nGatekeeper: neutral exam / test results;\ncase-consistent synthetic results\nfor unlisted tests (SDBench rule)", "#FDF1E4")
    box(0.265, 0.10, 0.30, 0.37, "4. Doctor agents (qwen3.5-9B, qwen2.5-7B)", "Instant answer | full vignette\nSingle agent: ask / exam / test / diagnose\nVirtual panel (MAI-DxO chain of debate):\nHypothesis, Challenger, Test-Chooser,\nStewardship, Checklist (+ ablations)", "#FDF1E4")
    box(0.62, 0.55, 0.375, 0.41, "5. Evaluation", "Accuracy: LLM judge, SDBench 5-point rubric\n(≥4 correct) | DDXPlus: exact match\nCost: $300 per visit + CPT-priced tests\nInformation recall: facts elicited\nDDXPlus probe on elicited evidence\n(information vs. reasoning failure)\nPersona effect: paired tests, bootstrap CIs", "#E9F5EC")
    box(0.62, 0.10, 0.375, 0.37, "6. Validity checks", "Patient audit: invented facts, persona\nadherence, leakage | gatekeeper audit\nJudge vs. frontier-LLM labels (Cohen's κ)\nDiagnostic-overshadowing detector\nError taxonomy of failed encounters", "#E9F5EC")
    arrow = dict(arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333")
    ax.add_patch(FancyArrowPatch((0.11, 0.60), (0.11, 0.525), **arrow))
    ax.add_patch(FancyArrowPatch((0.215, 0.78), (0.265, 0.78), **arrow))
    ax.add_patch(FancyArrowPatch((0.215, 0.30), (0.265, 0.30), **arrow))
    ax.add_patch(FancyArrowPatch((0.38, 0.47), (0.38, 0.55), **arrow))
    ax.add_patch(FancyArrowPatch((0.45, 0.55), (0.45, 0.47), **arrow))
    ax.text(0.375, 0.51, "action", ha="right", va="center", fontsize=af, style="italic")
    ax.text(0.455, 0.51, "reply / result", ha="left", va="center", fontsize=af, style="italic")
    ax.add_patch(FancyArrowPatch((0.565, 0.29), (0.62, 0.75), **arrow))
    ax.text(0.575, 0.50, "transcript,\ndiagnosis,\ncost", ha="left", va="center", fontsize=af, style="italic")
    ax.add_patch(FancyArrowPatch((0.81, 0.55), (0.81, 0.47), **arrow))
    ax.text(0.5, 0.03, "All models run locally (36 GB Apple M3 Pro, Ollama); no patient data leaves the machine; no MIMIC data.",
            ha="center", fontsize=af, color="#555")
    fig.tight_layout(pad=0.2)
    fig.savefig(path or FIGS / "workflow.png", dpi=300 if paper else 200, bbox_inches="tight", facecolor="white")
    return fig


SHORT = {"neutral": "Cooperative", "low_english": "Limited English", "poor_recall": "Poor recall",
         "confused": "Confused", "anxious_verbose": "Anxious-verbose", "stoic": "Stoic"}
P_COL = {"neutral": "#4C4C4C", "low_english": "#1F77B4", "poor_recall": "#2CA02C", "confused": "#9467BD",
         "anxious_verbose": "#FF7F0E", "stoic": "#D62728"}
D_MARK = {"single": "o", "panel": "s", "panel-nochallenger": "v", "panel-nostewardship": "^"}

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "savefig.bbox": "tight", "legend.frameon": True, "legend.facecolor": "white"})


def save(fig, name):
    fig.savefig(FIGS / name, dpi=200, facecolor="white", bbox_inches="tight")


def persona_bars(summ: pd.DataFrame, metric="correct_top1", doctors=("single", "panel"), title="", ylabel=None, ax=None,
                 legend=True):
    """summ: DataFrame with columns doctor, persona, <metric>, optional top1_lo/top1_hi."""
    ax = ax or plt.subplots(figsize=(8, 3.6))[1]
    ps = [p for p in PERSONA_ORDER if p in set(summ.persona)]
    w = 0.8 / len(doctors)
    for i, d in enumerate(doctors):
        s = summ[summ.doctor == d].set_index("persona").reindex(ps)
        x = np.arange(len(ps)) + (i - (len(doctors) - 1) / 2) * w
        err = None
        if metric == "correct_top1" and "top1_lo" in s:
            err = np.vstack([s[metric] - s.top1_lo, s.top1_hi - s[metric]]).clip(0)
        ax.bar(x, s[metric], w * 0.92, yerr=err, capsize=2, error_kw={"elinewidth": 0.8, "alpha": 0.7},
               color=PAL.get(d), label=DOCTOR_LABEL.get(d, d))
    ax.set_xticks(np.arange(len(ps)), [SHORT[p] for p in ps], fontsize=9)
    ax.set_ylabel(ylabel or metric); ax.set_title(title, fontsize=11)
    if legend:
        ax.legend(fontsize=8, loc="upper left", ncol=len(doctors))
    ax.margins(y=0.15)
    return ax


def frontier(summ: pd.DataFrame, ax=None, title="Accuracy vs. cost"):
    """Colour = persona, marker = doctor (no text labels, so nothing overlaps)."""
    from matplotlib.lines import Line2D
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    for r in summ.itertuples():
        ax.scatter(r.total_usd, r.correct_top1, s=90, color=P_COL[r.persona], marker=D_MARK.get(r.doctor, "o"),
                   edgecolor="k", linewidth=0.6, zorder=3)
    h1 = [Line2D([], [], ls="", marker="o", color=P_COL[p], markeredgecolor="k", label=SHORT[p]) for p in PERSONA_ORDER
          if p in set(summ.persona)]
    h2 = [Line2D([], [], ls="", marker=D_MARK[d], color="white", markeredgecolor="k", label=DOCTOR_LABEL[d])
          for d in D_MARK if d in set(summ.doctor)]
    l1 = ax.legend(handles=h1, title="Persona", fontsize=8, title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.add_artist(l1)
    ax.legend(handles=h2, title="Doctor", fontsize=8, title_fontsize=8, loc="lower left", bbox_to_anchor=(1.01, 0))
    ax.set_xlabel("Mean diagnostic cost per case (USD)"); ax.set_ylabel("Top-1 accuracy"); ax.set_title(title)
    return ax


def static_vs_sequential(t1: pd.DataFrame, ax=None):
    """Grouped bars: x = agent, colour = model; top-1 with CI, top-5 as diamonds."""
    ax = ax or plt.subplots(figsize=(9, 3.8))[1]
    agents = [d for d in ["instant", "static", "single", "panel", "panel-nochallenger", "panel-nostewardship"]
              if d in t1.index.get_level_values(0)]
    models = ["qwen2.5-7b", "qwen3.5-9b"]
    colors = {"qwen2.5-7b": "#A6BDDB", "qwen3.5-9b": "#1F3A5F"}
    w = 0.38
    for j, m in enumerate(models):
        xs, ys, lo, hi, t5 = [], [], [], [], []
        for i, d in enumerate(agents):
            if (d, m) in t1.index:
                r = t1.loc[(d, m)]
                xs.append(i + (j - 0.5) * w); ys.append(r.correct_top1); lo.append(r.correct_top1 - r.top1_lo)
                hi.append(r.top1_hi - r.correct_top1); t5.append(r.correct_top5)
        ax.bar(xs, ys, w * 0.95, yerr=[lo, hi], capsize=2, color=colors[m], label=f"{m} top-1",
               error_kw={"elinewidth": 0.8})
        ax.scatter(xs, t5, marker="D", s=28, color="#E4572E", zorder=3, label="top-5" if j else None)
    ax.set_xticks(range(len(agents)), [DOCTOR_LABEL[d].replace("Panel - ", "Panel −\n") for d in agents], fontsize=9)
    ax.set_ylabel("accuracy (judge score ≥ 4)"); ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Cooperative patient: top-1 accuracy (95 % bootstrap CI) and top-5 (red diamonds)", fontsize=11)
    return ax


def stacked_share(ct: pd.DataFrame, colors: dict, xlabel: str, title: str, ax=None, label_fn=None):
    ax = ax or plt.subplots(figsize=(9, 0.45 * len(ct) + 1.2))[1]
    left = np.zeros(len(ct))
    labels = [label_fn(i) if label_fn else str(i) for i in ct.index]
    for col in [c for c in colors if c in ct]:
        v = 100 * ct[col].values
        ax.barh(labels, v, left=left, color=colors[col], label=col.replace("_", " "), edgecolor="white")
        for y, (l, x) in enumerate(zip(left, v)):
            if x >= 8:
                ax.text(l + x / 2, y, f"{x:.0f}", ha="center", va="center", fontsize=8, color="white", weight="bold")
        left += v
    ax.set_xlim(0, 100); ax.set_xlabel(xlabel); ax.set_title(title, fontsize=11); ax.invert_yaxis()
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return ax
