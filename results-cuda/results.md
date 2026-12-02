# MNIST test results

- Checkpoint: `runs/best.pt` (epoch 19, val acc 0.9862)
- Model: patch=4, d_model=64, h=4, d_ff=256, n_layers=4, dropout=0.1
- **Test accuracy: 0.9867** (133 errors / 10000)

## Confusion matrix (rows = true, columns = predicted)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | 972 | 0 | 1 | 1 | 0 | 1 | 3 | 1 | 1 | 0 |
| **1** | 1 | 1131 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 |
| **2** | 1 | 5 | 1019 | 1 | 2 | 0 | 0 | 3 | 0 | 1 |
| **3** | 1 | 0 | 4 | 998 | 0 | 2 | 0 | 2 | 0 | 3 |
| **4** | 0 | 0 | 0 | 0 | 972 | 0 | 3 | 1 | 0 | 6 |
| **5** | 2 | 0 | 0 | 17 | 0 | 867 | 2 | 1 | 1 | 2 |
| **6** | 4 | 2 | 2 | 1 | 3 | 3 | 942 | 0 | 1 | 0 |
| **7** | 1 | 2 | 9 | 1 | 1 | 0 | 0 | 1012 | 0 | 2 |
| **8** | 4 | 0 | 2 | 5 | 0 | 0 | 1 | 0 | 959 | 3 |
| **9** | 0 | 0 | 0 | 1 | 6 | 2 | 0 | 2 | 3 | 995 |

## First 64 misclassified test digits

![misclassified](misclassified.png)
