"""Figures for the README and the slides, from the per-image data that MRP.analyze saves.

  fig1_maps.png                  example maps: each map's top 25% of patches, plus the center baseline
  fig2_deletion.png              deletion test vs random order, with the center baseline for comparison
  fig3_agreement_stability.png   standard -> adversarial: agreement between methods, stability under attack

Figures have no titles: the README section or slide title says what each shows.
Run from the repo root after MRP.analyze:  python -m MRP.figures
"""
import argparse
import os

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from MRP.analyze import bootstrap_ci, deletion_gain  # noqa: E402
from MRP.data import CLASSES  # noqa: E402

MODELS = ("standard", "adversarial")
MODEL_LABEL = {"standard": "Standard model", "adversarial": "Adversarially trained model"}
METHODS = ("gradient", "smoothgrad", "rollout")
LABEL = {"gradient": "Gradient", "smoothgrad": "SmoothGrad", "rollout": "AttnRollout", "center": "Center baseline"}
SHORT = {**LABEL, "center": "Center"}  # figure 1's column label, under a "Baseline" header
# Fixed color per method in every figure (first three slots of a CVD-validated categorical palette);
# the center baseline is a neutral gray, drawn hatched.
COLOR = {"gradient": "#257de0", "smoothgrad": "#f47230", "rollout": "#00b894", "center": "#9c9c9c"}
TEXT, TEXT2, GRIDLINE = "#191919", "#666666", "#e6e6e6"
TOP_FRACTION = 0.25  # figure 1 keeps each map's top 25% of patches (16 of 64)
SMALL, BASE, LARGE = 11.5, 13, 14.5  # font sizes (pt); figures are sized to show at about 1:1 on a slide

plt.rcParams.update({"font.size": BASE, "font.family": "DejaVu Sans", "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "xtick.labelsize": BASE, "ytick.labelsize": BASE,
                     "axes.spines.top": False, "axes.spines.right": False})


def center_map():
    """8x8 scores that decrease with distance from the image center (same as MRP.analyze)."""
    c = torch.arange(8.0) - 3.5
    return -(c.view(-1, 1) ** 2 + c.view(1, -1) ** 2).sqrt()


# ---- Figure 1 ------------------------------------------------------------------------------

def spotlight(ax, img, scores):
    """Image in color; patches outside the top TOP_FRACTION of `scores` (8x8) faded toward white."""
    keep = torch.zeros(64)
    keep[scores.flatten().argsort(descending=True, stable=True)[:int(64 * TOP_FRACTION)]] = 1
    keep = keep.view(8, 8).repeat_interleave(4, 0).repeat_interleave(4, 1)[..., None]
    rgb = img.permute(1, 2, 0)
    ax.imshow((rgb * (keep + (1 - keep) * 0.25) + (1 - keep) * 0.75).clamp(0, 1).numpy(),
              interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def first_per_class(y, n):
    seen, out = set(), []
    for i, c in enumerate(y.tolist()):
        if c not in seen:
            seen.add(c), out.append(i)
        if len(out) == n:
            break
    return out


def fig1(raw, path, n_images=4):
    x, y = raw["x"], raw["y"]
    idx = first_per_class(y[:len(x)], n_images)
    cols = [(None, None)] + [(mdl, m) for mdl in MODELS for m in METHODS] + [(None, "center")]
    fig = plt.figure(figsize=(11.6, 5.3))
    top, group_y = 0.83, 0.94
    gs = fig.add_gridspec(len(idx), len(cols), wspace=0.06, hspace=0.08,
                          left=0.07, right=0.99, top=top, bottom=0.02)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(len(cols))] for r in range(len(idx))]
    for r, i in enumerate(idx):
        for c, (mdl, m) in enumerate(cols):
            ax = axes[r][c]
            if m is None:
                ax.imshow(x[i].permute(1, 2, 0).numpy())
                ax.set_xticks([]), ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_ylabel(CLASSES[int(y[i])], color=TEXT, fontsize=LARGE, rotation=0, ha="right", va="center")
            elif m == "center":
                spotlight(ax, x[i], center_map())
            else:
                spotlight(ax, x[i], raw["maps"][mdl][m][i].view(8, 4, 8, 4).sum((1, 3)))
            if r == 0:
                ax.set_title(SHORT[m] if m else "Image", fontsize=BASE, color=TEXT)
    for label, c0, c1 in (("Standard model", 1, 3), ("Adversarially trained model", 4, 6), ("Baseline", 7, 7)):
        a0, a1 = axes[0][c0].get_position(), axes[0][c1].get_position()
        fig.text((a0.x0 + a1.x1) / 2, group_y, label, ha="center", color=TEXT, fontsize=LARGE, weight="bold")
        fig.add_artist(Line2D([a0.x0 + 0.004, a1.x1 - 0.004], [group_y - 0.013] * 2, color=TEXT2, lw=1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- Figure 2 ------------------------------------------------------------------------------

def fig2(raw, path):
    meths = list(METHODS) + ["center"]
    n = len(raw["y"])
    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    width, gap = 0.19, 0.02
    for g, mdl in enumerate(MODELS):
        deletion = raw["per_image"][mdl]["deletion"]
        for j, m in enumerate(meths):
            xpos = g + (j - 1.5) * (width + gap)
            v = deletion_gain(deletion, m).item()
            lo, hi = bootstrap_ci(lambda ix: deletion_gain(deletion, m, ix), n)
            ref = m == "center"
            ax.bar(xpos, v, width, color="white" if ref else COLOR[m], edgecolor=COLOR[m],
                   hatch="////" if ref else None, lw=1.2, zorder=2)
            ax.errorbar(xpos, v, yerr=[[v - lo], [hi - v]], color=TEXT, lw=1, capsize=2.5, zorder=3)
            ax.text(xpos, hi + 0.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=SMALL, color=TEXT)
    ax.set_xticks(range(len(MODELS)), [MODEL_LABEL[m] for m in MODELS], fontsize=LARGE, color=TEXT)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Faster confidence drop\nthan random order (%)", color=TEXT)
    ax.yaxis.grid(True, color=GRIDLINE, zorder=0)
    ax.set_ylim(0, 31)
    # an invisible errorbar, only so the legend can show the same symbol as the bars
    ci_handle = ax.errorbar([float("nan")], [float("nan")], yerr=[[1], [1]], fmt="none", color=TEXT, lw=1,
                            capsize=2.5, label="95% CI")
    ax.legend(handles=[Patch(facecolor="white" if m == "center" else COLOR[m], edgecolor=COLOR[m],
                             hatch="////" if m == "center" else None, label=LABEL[m]) for m in meths]
              + [ci_handle],
              frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- Figure 3 ------------------------------------------------------------------------------

def fig3(raw, path):
    roll = SHORT["rollout"]
    sections = [
        ("Agreement between methods", "agreement",
         [(f"Gradient ↔ {roll}", "gradient vs rollout"), (f"SmoothGrad ↔ {roll}", "smoothgrad vs rollout"),
          ("Gradient ↔ SmoothGrad", "gradient vs smoothgrad")]),
        ("Stability: map before vs. after attack", "attack_similarity",
         [(SHORT[m], m) for m in METHODS]),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 4.9))
    yy = 0.0
    for s_i, (header, kind, rows) in enumerate(sections):
        yy -= 1.3 if s_i else 0
        ax.text(-0.52, yy, header, ha="left", va="bottom", color=TEXT, weight="bold",
                transform=ax.get_yaxis_transform())
        for label, key in rows:
            yy -= 1
            means = {mdl: raw["per_image"][mdl][kind][key].mean().item() for mdl in MODELS}
            ax.annotate("", xy=(means["adversarial"], yy), xytext=(means["standard"], yy),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.2, shrinkA=5, shrinkB=5), zorder=1)
            ax.scatter(means["standard"], yy, s=55, facecolor="white", edgecolor=TEXT, lw=1.5, zorder=3)
            ax.scatter(means["adversarial"], yy, s=55, color=TEXT, zorder=3)
            ax.text(-0.02, yy, label, ha="right", va="center", color=TEXT, transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(yy - 0.6, 0.4)
    ax.set_xlim(0.35, 1.0)
    ax.xaxis.grid(True, color=GRIDLINE)
    ax.set_xlabel("Spearman rank correlation between maps (higher = more similar)")
    ax.scatter([], [], s=55, facecolor="white", edgecolor=TEXT, lw=1.5, label=MODEL_LABEL["standard"])
    ax.scatter([], [], s=55, color=TEXT, label=MODEL_LABEL["adversarial"])
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(left=0.36, top=0.9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="runs/mrp-analysis.pt")
    p.add_argument("--out-dir", default="MRP/results")
    args = p.parse_args()

    raw = torch.load(args.raw)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, fn in (("fig1_maps.png", fig1), ("fig2_deletion.png", fig2),
                     ("fig3_agreement_stability.png", fig3)):
        fn(raw, os.path.join(args.out_dir, name))
        print(f"-> {os.path.join(args.out_dir, name)}")


if __name__ == "__main__":
    main()
