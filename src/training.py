"""Training dua fase yang dipakai bersama oleh kedua model."""
import argparse, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.dataset import class_weights, make_loaders
from src.models import ROOT, build_model, checkpoint, head


def run_epoch(model, loader, loss_fn, device, opt=None, scaler=None):
    total, truth, pred = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(opt is not None), torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = loss_fn(out, y)
        if opt:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += loss.item() * len(y)
        truth += y.tolist()
        pred += out.argmax(1).tolist()
    n = len(truth)
    return total / n, float(np.mean(np.array(truth) == pred)), f1_score(truth, pred, average="macro")


def train(name):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    loaders = make_loaders(args.batch_size, args.workers)
    model = build_model(name).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(loaders["train"].dataset).to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint(name).parent.mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    history, best, wait = [], -1.0, 0

    for epoch in range(1, args.epochs + 1):
        if epoch in (1, 4):  # fase 1: head saja; fase 2: seluruh jaringan
            frozen = epoch == 1
            model.requires_grad_(not frozen)
            head(name, model).requires_grad_(True)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3 if frozen else 1e-4)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
        model.train()
        if epoch < 4:  # BatchNorm backbone tidak ikut berubah
            model.eval(); head(name, model).train()
        tl, ta, _ = run_epoch(model, loaders["train"], loss_fn, device, opt, scaler)
        model.eval()
        vl, va, vf = run_epoch(model, loaders["val"], loss_fn, device)
        sched.step(vl)
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va, val_macro_f1=vf))
        pd.DataFrame(history).to_csv(ROOT / "results" / f"{name}_history.csv", index=False)
        print(f"Epoch {epoch}: loss {tl:.4f}/{vl:.4f} | acc {ta:.4f}/{va:.4f} | val F1 {vf:.4f}")
        if vf > best:
            best, wait = vf, 0
            torch.save(model.state_dict(), checkpoint(name))
        elif epoch >= 4:
            wait += 1
            if wait >= 4:
                print("Early stopping")
                break

    h = pd.DataFrame(history).set_index("epoch")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    h[["train_loss", "val_loss"]].plot(ax=ax[0], title="Loss")
    h[["train_acc", "val_acc"]].plot(ax=ax[1], title="Accuracy")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / f"{name}_training.png", dpi=130)
