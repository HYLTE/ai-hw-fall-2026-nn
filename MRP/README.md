# Does adversarial training make a ViT more interpretable?

A mini research project on CIFAR-10. We train two identical small vision transformers, one
normally and one with PGD adversarial training, and compare their gradient, SmoothGrad and
attention-rollout maps. The robust model's maps are more stable and agree more with each other,
but on a deletion test none of them beats a fixed map that just highlights the image center.

**Slides:** [Adversarial-Training-and-ViT-Interpretability.pdf](Adversarial-Training-and-ViT-Interpretability.pdf)

## Run

From the repo root (times on an RTX A6000):

```sh
uv sync
uv run python -m MRP.train --adv-eps 0 --out runs/mrp-std.pt   # standard model, ~17 min
uv run python -m MRP.train --adv-eps 8 --out runs/mrp-adv.pt   # adversarially trained, ~77 min
uv run python -m MRP.analyze                                   # metrics -> MRP/results/ (~1 min)
uv run python -m MRP.figures                                   # figures -> MRP/results/fig*.png
google-chrome --headless --no-pdf-header-footer \
  --print-to-pdf=MRP/Adversarial-Training-and-ViT-Interpretability.pdf MRP/slides/slides.html
```
