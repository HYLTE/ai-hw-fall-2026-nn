# Does adversarial training make a ViT more interpretable? Results

Two identical small ViTs on CIFAR-10, one trained normally (*standard*) and one with PGD
adversarial training (*adversarial*). Explanation metrics use the first 1000 test images that
both models classify correctly; ± is the standard deviation over images.
Checkpoints: `runs/mrp-std.pt`, `runs/mrp-adv.pt`.

## Accuracy

|  | Standard | Adversarial |
|---|--:|--:|
| Clean | 85.0% | 73.4% |
| PGD-20, ε = 8/255 | 0.0% | 33.7% |

## 1. Example maps

Each image is split into 64 patches (8×8); each map shows its top 25% (16 patches).

![example maps](fig1_maps.png)

## 2. Stability and agreement

![agreement and stability](fig3_agreement_stability.png)

**Agreement between methods** (Spearman rank correlation of patch scores, higher = more similar).
The last two rows compare with the center baseline and are not in the figure.

|  | Standard | Adversarial |
|---|--:|--:|
| Gradient ↔ AttnRollout | 0.467 ± 0.206 | 0.559 ± 0.223 |
| SmoothGrad ↔ AttnRollout | 0.433 ± 0.190 | 0.571 ± 0.219 |
| Gradient ↔ SmoothGrad | 0.456 ± 0.193 | 0.824 ± 0.116 |
| AttnRollout ↔ Center baseline | 0.435 ± 0.186 | 0.460 ± 0.240 |
| SmoothGrad ↔ Center baseline | 0.407 ± 0.170 | 0.556 ± 0.193 |

**Stability under attack** (Spearman between the map on an image and on its PGD-20 version).
*Flipped*: images whose prediction the attack changed.

|  | Standard | Adversarial |
|---|--:|--:|
| Attack success rate | 100.0% | 49.9% |
| Gradient (all) | 0.555 ± 0.174 | 0.860 ± 0.084 |
| Gradient (flipped) | 0.555 ± 0.174 | 0.855 ± 0.085 |
| Gradient (not flipped) | – | 0.866 ± 0.083 |
| SmoothGrad (all) | 0.660 ± 0.132 | 0.901 ± 0.070 |
| SmoothGrad (flipped) | 0.660 ± 0.132 | 0.895 ± 0.078 |
| SmoothGrad (not flipped) | – | 0.907 ± 0.060 |
| AttnRollout (all) | 0.947 ± 0.031 | 0.988 ± 0.010 |
| AttnRollout (flipped) | 0.947 ± 0.031 | 0.987 ± 0.012 |
| AttnRollout (not flipped) | – | 0.990 ± 0.008 |

## 3. Deletion test

Patches are grayed out 4 at a time, from each map's highest score down; the score is the mean
true-class probability over the 17 steps (lower = faster drop). Bars in the figure show how much
faster each map drops than random order, with bootstrap 95% CIs.

![deletion test](fig2_deletion.png)

| Mean probability | Standard | Adversarial |
|---|--:|--:|
| Gradient | 0.405 (-22%) | 0.306 (-12%) |
| SmoothGrad | 0.399 (-23%) | 0.289 (-17%) |
| AttnRollout | 0.400 (-23%) | 0.310 (-11%) |
| Center baseline | 0.390 (-25%) | 0.292 (-16%) |
| Random order | 0.517 | 0.349 |

In parentheses: change relative to random order. Compare methods within a model: the
adversarial model is less confident overall and also reacts less to gray patches,
whatever their order.

**Map minus center baseline** (percentage points of faster drop than random; paired bootstrap
95% CI over the same images; an interval containing 0 is a tie). No map beats the center.

|  | Standard | Adversarial |
|---|--:|--:|
| Gradient | -2.9 [-4.9, -0.7] below | -3.9 [-5.9, -2.0] below |
| SmoothGrad | -1.7 [-3.4, +0.2] tie | +0.9 [-0.9, +2.8] tie |
| AttnRollout | -1.9 [-4.0, +0.2] tie | -4.9 [-7.0, -2.9] below |

## Sanity check

Spearman between maps from the trained model and from a randomly initialized one
(lower = the map depends more on what the model learned).

|  | Standard | Adversarial |
|---|--:|--:|
| Gradient | 0.120 ± 0.332 | 0.023 ± 0.328 |
| SmoothGrad | 0.053 ± 0.326 | -0.016 ± 0.317 |
| AttnRollout | 0.108 ± 0.242 | 0.258 ± 0.360 |
