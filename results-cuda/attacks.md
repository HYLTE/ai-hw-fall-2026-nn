# Adversarial attacks on the MNIST transformer

- Checkpoint: `runs/best.pt`, first 10000 test images
- Threat model: white-box, untargeted, ‖x_adv − x‖∞ ≤ ε on [0, 1] pixels
- **Recognition rate before attacks: 0.9867** (9867 / 10000)
- Attack success rate (ASR): fraction of correctly classified images that the attack misclassifies
- Accuracy under attack: recognition rate × (1 − ASR)

| Attack | Settings |
|---|---|
| FGSM | 1 step |
| I-FGSM | 10 steps, α = ε/10 |
| PGD | 40 steps, α = 2.5ε/40, random start |
| MI-FGSM | 10 steps, α = ε/10, μ = 1.0 |

## Attack success rate

| ε | FGSM | I-FGSM | PGD | MI-FGSM |
|---|---|---|---|---|
| 0.1 | 0.2159 | 0.3807 | 0.5674 | 0.3165 |
| 0.2 | 0.4411 | 0.8737 | 0.9973 | 0.7551 |
| 0.3 | 0.6032 | 0.9886 | 1.0000 | 0.9463 |

## Accuracy under attack

| ε | FGSM | I-FGSM | PGD | MI-FGSM |
|---|---|---|---|---|
| 0.1 | 0.7737 | 0.6111 | 0.4268 | 0.6744 |
| 0.2 | 0.5515 | 0.1246 | 0.0027 | 0.2416 |
| 0.3 | 0.3915 | 0.0112 | 0.0000 | 0.0530 |

## Examples at ε = 0.2

![adversarial examples](adversarial_examples.png)

Image rows, top to bottom: clean, FGSM, I-FGSM, PGD, MI-FGSM. Cells are the model's predictions.

| | #1 | #2 | #3 | #4 | #5 | #6 | #7 | #8 |
|---|---|---|---|---|---|---|---|---|
| true label | 7 | 2 | 1 | 0 | 4 | 1 | 4 | 9 |
| clean | 7 | 2 | 1 | 0 | 4 | 1 | 4 | 9 |
| FGSM | 7 | 1 | 1 | 0 | 9 | 1 | 9 | 9 |
| I-FGSM | 3 | 1 | 7 | 9 | 9 | 7 | 9 | 4 |
| PGD | 3 | 1 | 7 | 4 | 9 | 7 | 9 | 4 |
| MI-FGSM | 3 | 1 | 7 | 9 | 9 | 7 | 9 | 4 |
