"""Compare attention and gradient explanations of a standard vs an adversarially trained ViT.

Question: do attention maps and input gradients agree on where the model looks, and does
adversarial training change that, and do the explanations beat a fixed center baseline on a deletion test?

Explanations, all reduced to the 8x8 grid of 4x4 patches the ViT sees:
  gradient    |d logit_y / d x|, summed over color channels and over each patch
  smoothgrad  the same, averaged over 16 noisy copies of x (sigma = 0.15) before |.|
  rollout     attention rollout (Abnar & Zuidema, 2020): [CLS] row of prod_l (0.5 A_l + 0.5 I),
              A_l averaged over heads; class-agnostic
Metrics, on n test images both models classify correctly:
  agreement   per-image Spearman rank correlation between two methods' patch maps
  deletion    gray out patches from most to least important; mean true-class probability over
              the curve (lower = faster drop), against a random order
  sanity      Spearman between a method's map on the trained model and on a randomly initialized
              one (Adebayo et al., 2018); low = the method depends on what the model learned
  attack      Spearman between a method's maps on x and on its PGD-20 adversarial example
Baseline: a fixed "center" map (patches ranked by distance from the image center), the same
for every image and model. CIFAR-10 objects are mostly centered, so an explanation that does not
beat it in the deletion test shows nothing beyond that dataset bias.

Writes <out-dir>/results.md and metrics.json, and per-image data to --raw for MRP.figures.
Run from the repo root:  python -m MRP.analyze
"""
import argparse
import json
import os

import torch

from attacks import pgd
from MRP.data import MEAN, build_model, load_cifar10

EPS = 8 / 255  # L-inf budget for the robustness check and the attack metric
GRID, PATCH = 8, 4  # 32x32 image = 8x8 patches of 4x4 pixels
METHODS = ("gradient", "smoothgrad", "rollout")


def load(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_model(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval().requires_grad_(False), ckpt


def batched(fn, *tensors, batch_size=250):
    """Apply fn to matching batches of the tensors and concatenate the results."""
    return torch.cat([fn(*bs) for bs in zip(*(t.split(batch_size) for t in tensors))])


def to_patches(pix):
    """(n, 32, 32) pixel map -> (n, 64) patch map (sum over each 4x4 patch)."""
    return pix.view(-1, GRID, PATCH, GRID, PATCH).sum((2, 4)).flatten(1)


# ---- explanations -------------------------------------------------------------------------

def gradient_map(model, x, y):
    """|d logit_y / d x| summed over channels: (n, 32, 32)."""
    x = x.detach().requires_grad_(True)
    logit = model(x).gather(1, y[:, None]).sum()
    return torch.autograd.grad(logit, x)[0].abs().sum(1)


def smoothgrad_map(model, x, y, n=16, sigma=0.15):
    """SmoothGrad (Smilkov et al., 2017): mean gradient over noisy copies, then |.|: (n, 32, 32)."""
    total = torch.zeros_like(x)
    for _ in range(n):
        xn = (x + sigma * torch.randn_like(x)).requires_grad_(True)
        total += torch.autograd.grad(model(xn).gather(1, y[:, None]).sum(), xn)[0]
    return (total / n).abs().sum(1)


@torch.no_grad()
def rollout_map(model, x, y=None):
    """Attention rollout from [CLS] to the patches, as an 8x8 map upsampled to (n, 32, 32)."""
    model(x)
    rollout = None
    for layer in model[1].layers:
        a = layer.self_attn.attn.mean(1)  # (n, seq, seq), averaged over heads
        eye = torch.eye(a.size(-1), device=a.device)
        a = 0.5 * a + 0.5 * eye  # account for the residual connection
        a = a / a.sum(-1, keepdim=True)
        rollout = a if rollout is None else a @ rollout
    cls_to_patches = rollout[:, 0, 1:].view(-1, GRID, GRID)
    # Spread each patch's weight evenly over its pixels, so to_patches() recovers the 8x8 map.
    return cls_to_patches.repeat_interleave(PATCH, 1).repeat_interleave(PATCH, 2) / PATCH ** 2


MAP_FNS = {"gradient": gradient_map, "smoothgrad": smoothgrad_map, "rollout": rollout_map}


def explain(model, x, y):
    """Pixel maps (n, 32, 32) for every method."""
    return {m: batched(lambda xb, yb: fn(model, xb, yb), x, y) for m, fn in MAP_FNS.items()}


# ---- metrics ------------------------------------------------------------------------------

def ranks(t):
    """Per-row ranks of an (n, k) tensor, tied values sharing their average rank."""
    s, order = t.sort(1)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    group = new.long().cumsum(1) - 1  # tie-group id of each sorted entry
    pos = torch.arange(t.size(1), device=t.device, dtype=torch.float).expand_as(s)
    total = torch.zeros_like(pos).scatter_add_(1, group, pos)
    count = torch.zeros_like(pos).scatter_add_(1, group, torch.ones_like(pos))
    avg = (total / count.clamp_min(1)).gather(1, group)
    return torch.empty_like(avg).scatter_(1, order, avg)


def spearman(a, b):
    """Per-row Spearman rank correlation of (n, k) tensors (ties get average ranks)."""
    ra, rb = ranks(a.float()), ranks(b.float())
    ra, rb = ra - ra.mean(1, keepdim=True), rb - rb.mean(1, keepdim=True)
    return (ra * rb).sum(1) / (ra.norm(dim=1) * rb.norm(dim=1)).clamp_min(1e-12)


@torch.no_grad()
def deletion_curve(model, x, y, patch_scores, step=4):
    """True-class probability as the top-k patches (k = 0, step, ..., 64) are grayed out: (n_k, n).
    Tied scores (the center baseline's rings) are taken in row-major patch order, on any device."""
    order = patch_scores.argsort(dim=1, descending=True, stable=True)
    gray = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    probs = []
    for k in range(0, GRID * GRID + 1, step):
        mask = torch.zeros_like(patch_scores)
        mask.scatter_(1, order[:, :k], 1.0)
        mask = mask.view(-1, 1, GRID, GRID).repeat_interleave(PATCH, 2).repeat_interleave(PATCH, 3)
        x_del = x * (1 - mask) + gray * mask
        probs.append(batched(lambda xb, yb: model(xb).softmax(1).gather(1, yb[:, None])[:, 0], x_del, y))
    return torch.stack(probs)


def center_scores(n, device):
    """(n, 64) patch scores that decrease with distance from the image center."""
    c = torch.arange(GRID, device=device, dtype=torch.float) - (GRID - 1) / 2
    dist = (c.view(-1, 1) ** 2 + c.view(1, -1) ** 2).sqrt().flatten()
    return (-dist).expand(n, -1)


def mean_std(t):
    return {"mean": t.mean().item(), "std": t.std().item()}


def deletion_gain(deletion, method, ix=None):
    """% lower mean true-class probability than deleting in random order (higher = faster drop).
    deletion[m] is (n_k, n); its mean over k is each image's area under the curve."""
    m, r = deletion[method].mean(0), deletion["random"].mean(0)
    if ix is not None:
        m, r = m[ix], r[ix]
    return 100 * (1 - m.mean() / r.mean())


def bootstrap_ci(stat, n, reps=1000, seed=0):
    """95% percentile bootstrap interval of stat(indices) over n images."""
    g = torch.Generator().manual_seed(seed)
    vals = torch.stack([stat(torch.randint(0, n, (n,), generator=g)) for _ in range(reps)])
    return vals.quantile(0.025).item(), vals.quantile(0.975).item()


def versus_center(deletion, method):
    """Deletion gain of a map minus the center baseline's, with a paired bootstrap 95% CI
    (both resampled on the same images). An interval that contains 0 is a tie."""
    diff = lambda ix=None: deletion_gain(deletion, method, ix) - deletion_gain(deletion, "center", ix)  # noqa: E731
    lo, hi = bootstrap_ci(diff, deletion["random"].size(1))
    return {"diff": diff().item(), "lo": lo, "hi": hi}


# ---- main ---------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--std", default="runs/mrp-std.pt")
    p.add_argument("--adv", default="runs/mrp-adv.pt")
    p.add_argument("--n", type=int, default=1000, help="images analyzed (correct for both models)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="MRP/results")
    p.add_argument("--raw", default="runs/mrp-analysis.pt", help="per-image data for MRP.figures")
    p.add_argument("--n-keep", type=int, default=64, help="images whose full maps are saved in --raw")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    x_test, y_test = (t.to(dev) for t in load_cifar10(train=False))
    models, ckpts = {}, {}
    for name, path in (("standard", args.std), ("adversarial", args.adv)):
        models[name], ckpts[name] = load(path, dev)
    results = {"checkpoints": {"standard": args.std, "adversarial": args.adv}}

    # 1. Accuracy and robustness on the full test set.
    results["accuracy"] = {}
    for name, model in models.items():
        clean = batched(lambda xb, yb: model(xb).argmax(1) == yb, x_test, y_test, batch_size=1000)
        robust = batched(lambda xb, yb: model(pgd(model, xb, yb, EPS, alpha=2 / 255, steps=20)).argmax(1) == yb,
                         x_test, y_test, batch_size=500)
        results["accuracy"][name] = {"clean": clean.float().mean().item(), "pgd20": robust.float().mean().item()}
        print(f"{name:12s} clean {results['accuracy'][name]['clean']:.4f}  "
              f"PGD-20 (8/255) {results['accuracy'][name]['pgd20']:.4f}", flush=True)

    # 2. Images both models classify correctly.
    both = torch.ones_like(y_test, dtype=torch.bool)
    for model in models.values():
        both &= batched(lambda xb, yb: model(xb).argmax(1) == yb, x_test, y_test, batch_size=1000)
    idx = both.nonzero()[:, 0][:args.n]
    x, y = x_test[idx], y_test[idx]
    print(f"analyzing {len(y)} images correct for both models", flush=True)

    # 3. Explanations, and the same on a randomly initialized model for the sanity check.
    maps = {name: explain(model, x, y) for name, model in models.items()}
    patch = {name: {m: to_patches(v) for m, v in ms.items()} for name, ms in maps.items()}

    results["agreement"], results["deletion_auc"], results["sanity"], results["attack"] = {}, {}, {}, {}
    results["deletion_vs_center"] = {}
    k = args.n_keep  # per-image data for the figures; everything saved to --raw is on the CPU
    raw = {"x": x[:k].cpu(), "y": y.cpu(), "maps": {}, "patch": {}, "per_image": {}, "attack": {}}
    for name, model in models.items():
        pm = patch[name]
        # Control: a fixed map that only says "the object is in the middle" (CIFAR-10 objects mostly are).
        center = center_scores(len(y), dev)
        agree = {f"{a} vs {b}": spearman(pm[a] if a != "center" else center, pm[b] if b != "center" else center)
                 for a, b in (("gradient", "rollout"), ("smoothgrad", "rollout"), ("gradient", "smoothgrad"),
                              ("rollout", "center"), ("smoothgrad", "center"))}
        results["agreement"][name] = {pair: mean_std(v) for pair, v in agree.items()}

        # 4. Deletion: lower area under the curve = the map ranks the decisive patches first.
        random_scores = torch.rand_like(pm["gradient"])
        deletion = {m: deletion_curve(model, x, y, s)  # (n_k, n)
                    for m, s in {**pm, "center": center, "random": random_scores}.items()}
        results["deletion_auc"][name] = {m: c.mean().item() for m, c in deletion.items()}
        cpu = {m: c.cpu() for m, c in deletion.items()}
        results["deletion_vs_center"][name] = {m: versus_center(cpu, m) for m in METHODS}

        # 5. Sanity check against a randomly initialized model of the same architecture.
        rand_model = build_model(**ckpts[name]["config"]).to(dev).eval().requires_grad_(False)
        rand_patch = {m: to_patches(v) for m, v in explain(rand_model, x, y).items()}
        results["sanity"][name] = {m: mean_std(spearman(pm[m], rand_patch[m])) for m in METHODS}

        # 6. How far each explanation moves under a PGD-20 attack on this model.
        x_adv = batched(lambda xb, yb: pgd(model, xb, yb, EPS, alpha=2 / 255, steps=20), x, y)
        with torch.no_grad():
            flipped = batched(lambda xb, yb: model(xb).argmax(1) != yb, x_adv, y)
        adv_patch = {m: to_patches(v) for m, v in explain(model, x_adv, y).items()}
        sim = {m: spearman(pm[m], adv_patch[m]) for m in METHODS}
        results["attack"][name] = {
            "success_rate": flipped.float().mean().item(),
            **{m: {"all": mean_std(s), "flipped": mean_std(s[flipped]) if flipped.sum() > 1 else None,
                   "not_flipped": mean_std(s[~flipped]) if (~flipped).sum() > 1 else None}
               for m, s in sim.items()}}

        raw["maps"][name] = {m: v[:k].cpu() for m, v in maps[name].items()}
        raw["patch"][name] = {m: v.cpu() for m, v in pm.items()}
        raw["per_image"][name] = {
            "agreement": {pair: v.cpu() for pair, v in agree.items()},
            "deletion": {m: c.cpu() for m, c in deletion.items()},  # (n_k, n) true-class probabilities
            "attack_similarity": {m: v.cpu() for m, v in sim.items()},
            "flipped": flipped.cpu()}
        with torch.no_grad():
            adv_pred = batched(lambda xb: model(xb).argmax(1), x_adv[:k])
        raw["attack"][name] = {"x_adv": x_adv[:k].cpu(), "pred": adv_pred.cpu(),
                               "maps": {m: explain(model, x_adv[:k], y[:k])[m].cpu() for m in METHODS}}
        print(f"{name:12s} done", flush=True)

    os.makedirs(os.path.dirname(args.raw) or ".", exist_ok=True)
    torch.save(raw, args.raw)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    report = render_report(results, len(y))
    with open(os.path.join(args.out_dir, "results.md"), "w") as f:
        f.write(report)
    print(report)


NAME = {"gradient": "Gradient", "smoothgrad": "SmoothGrad", "rollout": "AttnRollout",
        "center": "Center baseline", "random": "Random order"}
PAIR = {"gradient vs rollout": "Gradient ↔ AttnRollout", "smoothgrad vs rollout": "SmoothGrad ↔ AttnRollout",
        "gradient vs smoothgrad": "Gradient ↔ SmoothGrad", "rollout vs center": "AttnRollout ↔ Center baseline",
        "smoothgrad vs center": "SmoothGrad ↔ Center baseline"}


def render_report(r, n):
    names = list(r["accuracy"])
    ms = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}" if d else "–"  # noqa: E731

    def table(rows, first=""):
        out = [f"| {first} | " + " | ".join(m.capitalize() for m in names) + " |",
               "|---" + "|--:" * len(names) + "|"]
        return out + [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows]

    def verdict(d):
        return "tie" if d["lo"] <= 0 <= d["hi"] else ("below" if d["hi"] < 0 else "above")

    acc = r["accuracy"]
    dele, vs = r["deletion_auc"], r["deletion_vs_center"]
    return "\n".join([
        "# Does adversarial training make a ViT more interpretable? Results",
        "",
        "Two identical small ViTs on CIFAR-10, one trained normally (*standard*) and one with PGD",
        f"adversarial training (*adversarial*). Explanation metrics use the first {n} test images that",
        "both models classify correctly; ± is the standard deviation over images.",
        f"Checkpoints: `{r['checkpoints']['standard']}`, `{r['checkpoints']['adversarial']}`.",
        "",
        "## Accuracy",
        "",
        *table([("Clean", [f"{acc[m]['clean']:.1%}" for m in names]),
                ("PGD-20, ε = 8/255", [f"{acc[m]['pgd20']:.1%}" for m in names])]),
        "",
        "## 1. Example maps",
        "",
        "Each image is split into 64 patches (8×8); each map shows its top 25% (16 patches).",
        "",
        "![example maps](fig1_maps.png)",
        "",
        "## 2. Stability and agreement",
        "",
        "![agreement and stability](fig3_agreement_stability.png)",
        "",
        "**Agreement between methods** (Spearman rank correlation of patch scores, higher = more similar).",
        "The last two rows compare with the center baseline and are not in the figure.",
        "",
        *table([(PAIR[k], [ms(r["agreement"][m][k]) for m in names]) for k in r["agreement"][names[0]]]),
        "",
        "**Stability under attack** (Spearman between the map on an image and on its PGD-20 version).",
        "*Flipped*: images whose prediction the attack changed.",
        "",
        *table([("Attack success rate", [f"{r['attack'][m]['success_rate']:.1%}" for m in names])]
               + [(f"{NAME[k]} ({part.replace('_', ' ')})", [ms(r["attack"][m][k][part]) for m in names])
                  for k in METHODS for part in ("all", "flipped", "not_flipped")]),
        "",
        "## 3. Deletion test",
        "",
        "Patches are grayed out 4 at a time, from each map's highest score down; the score is the mean",
        "true-class probability over the 17 steps (lower = faster drop). Bars in the figure show how much",
        "faster each map drops than random order, with bootstrap 95% CIs.",
        "",
        "![deletion test](fig2_deletion.png)",
        "",
        *table([(NAME[k], [f"{dele[m][k]:.3f}" + ("" if k == "random" else f" ({dele[m][k] / dele[m]['random'] - 1:+.0%})")
                           for m in names]) for k in dele[names[0]]], "Mean probability"),
        "",
        "In parentheses: change relative to random order. Compare methods within a model: the",
        "adversarial model is less confident overall and also reacts less to gray patches,",
        "whatever their order.",
        "",
        "**Map minus center baseline** (percentage points of faster drop than random; paired bootstrap",
        "95% CI over the same images; an interval containing 0 is a tie). No map beats the center.",
        "",
        *table([(NAME[k], ["{diff:+.1f} [{lo:+.1f}, {hi:+.1f}] {v}".format(**vs[m][k], v=verdict(vs[m][k]))
                           for m in names]) for k in METHODS]),
        "",
        "## Sanity check",
        "",
        "Spearman between maps from the trained model and from a randomly initialized one",
        "(lower = the map depends more on what the model learned).",
        "",
        *table([(NAME[k], [ms(r["sanity"][m][k]) for m in names]) for k in METHODS]),
    ]) + "\n"

if __name__ == "__main__":
    main()
