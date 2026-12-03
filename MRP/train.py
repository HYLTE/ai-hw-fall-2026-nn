"""Train a small ViT on CIFAR-10, either normally (--adv-eps 0) or with PGD adversarial training.

Both runs share one recipe (AdamW, warmup + cosine LR, crop/flip augmentation); only the
training inputs differ, so the two models are a matched pair. Run from the repo root:
    python -m MRP.train --adv-eps 0 --out runs/mrp-std.pt
    python -m MRP.train --adv-eps 8 --out runs/mrp-adv.pt
"""
import argparse
import math
import os
import time

import torch
from torch.nn import functional as F

from attacks import pgd
from MRP.data import augment, build_model, load_cifar10


@torch.no_grad()
def accuracy(model, x, y, batch_size=1000):
    model.eval()
    return sum((model(xb).argmax(1) == yb).sum().item()
               for xb, yb in zip(x.split(batch_size), y.split(batch_size))) / len(y)


def robust_accuracy(model, x, y, eps, batch_size=500):
    """Accuracy under PGD-10 (alpha = eps/4, random start); a quick check during training."""
    model.eval()
    correct = 0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        with torch.autocast("cuda", torch.bfloat16, enabled=xb.is_cuda):
            x_adv = pgd(model, xb, yb, eps, alpha=eps / 4, steps=10)
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == yb).sum().item()
    return correct / len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adv-eps", type=float, default=0, help="PGD training budget in 1/255 units; 0 = standard")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5, help="warmup epochs")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=384)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    x_train, y_train = (t.to(dev) for t in load_cifar10(train=True))
    x_test, y_test = (t.to(dev) for t in load_cifar10(train=False))

    config = dict(patch=4, d_model=args.d_model, h=args.heads, d_ff=args.d_ff,
                  n_layers=args.layers, dropout=args.dropout)
    model = build_model(**config).to(dev)
    print(f"device: {dev}  parameters: {sum(p.numel() for p in model.parameters()):,}  "
          f"adv eps: {args.adv_eps}/255", flush=True)

    steps_per_epoch = len(x_train) // args.batch_size
    total, warmup = args.epochs * steps_per_epoch, args.warmup * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup
        else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    eps = args.adv_eps / 255

    for epoch in range(1, args.epochs + 1):
        start, total_loss = time.time(), 0.0
        perm = torch.randperm(len(x_train), device=dev)
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            x, y = augment(x_train[idx]), y_train[idx]
            if eps > 0:  # Madry et al.: train on PGD-7 examples, alpha = eps/4, random start
                model.eval()  # attack the model without dropout
                with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
                    x = pgd(model, x, y, eps, alpha=eps / 4, steps=7)
            model.train()
            with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
                loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        line = (f"epoch {epoch:3d}  lr {scheduler.get_last_lr()[0]:.2e}  "
                f"loss {total_loss / steps_per_epoch:.4f}  test acc {accuracy(model, x_test, y_test):.4f}")
        if epoch % 10 == 0 or epoch == args.epochs:  # PGD-10 at 8/255 on 1000 test images
            line += f"  PGD acc {robust_accuracy(model, x_test[:1000], y_test[:1000], 8 / 255):.4f}"
        print(line + f"  ({time.time() - start:.0f}s)", flush=True)

    # No model selection: the final model is kept, so the test set is only used for reporting.
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"config": config, "adv_eps": args.adv_eps, "epochs": args.epochs,
                "state_dict": model.state_dict()}, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
