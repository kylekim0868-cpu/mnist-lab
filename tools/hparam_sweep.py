# -*- coding: utf-8 -*-
"""
하이퍼파라미터 비교 실험.

baseline(hidden 128, SGD lr 0.1, batch 128, seed 0)에서 하나만 바꿔 가며
epoch마다 train/test의 loss와 정확도를 잰다. 그림은 docs/hparam_*.png로 저장한다.

    epochs  전체 60000장으로 200 epoch: 언제 과적합이 시작되나
    small   1000장만 써서 500 epoch: 데이터가 적으면 과적합이 어떻게 달라지나
    lr      learning rate
    batch   batch size
    hidden  hidden size

실행:
    python tools/hparam_sweep.py              # 전부
    python tools/hparam_sweep.py lr batch     # 골라서
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_mnist
from losses import SoftmaxWithLoss
from network import TwoLayerNet
from optimizers import SGD
from training import train

DOCS = ROOT / "docs"
(x_train, y_train), (x_test, y_test) = load_mnist(str(ROOT / "data"))


def measure(model, x, y):
    logits = model.predict(x)
    loss = SoftmaxWithLoss().forward(logits, y)
    return float(loss), float(np.mean(logits.argmax(axis=1) == y) * 100)


def run(epochs, lr=0.1, batch_size=128, hidden=128, n_train=None):
    """epoch 0(학습 전)부터 epoch마다 train/test loss·정확도와 누적 시간을 기록한다."""
    xtr, ytr = x_train[:n_train], y_train[:n_train]
    model = TwoLayerNet(hidden_size=hidden, seed=0)
    optimizer = SGD(lr=lr)
    log = {k: [] for k in ("train_loss", "train_acc", "test_loss", "test_acc", "time")}
    start = time.time()
    for epoch in range(epochs + 1):
        if epoch > 0:
            # train()을 1 epoch씩 부른다. seed를 epoch마다 바꿔 섞는 순서도 매번 다르게
            train(model, SoftmaxWithLoss(), optimizer, xtr, ytr,
                  epochs=1, batch_size=batch_size, seed=epoch, verbose=False)
        log["time"].append(time.time() - start)
        for split, x, y in (("train", xtr, ytr), ("test", x_test, y_test)):
            loss, acc = measure(model, x, y)
            log[f"{split}_loss"].append(loss)
            log[f"{split}_acc"].append(acc)
        if not np.isfinite(log["train_loss"][-1]):
            break  # 발산
    log["params"] = sum(p.size for p in model.params.values())
    log["updates_per_epoch"] = -(-len(xtr) // batch_size)
    return log


def summary_row(name, log):
    best = int(np.argmax(log["test_acc"]))
    return (f"| {name} | {log['params']:,} | {log['train_loss'][-1]:.4f} | {log['test_loss'][-1]:.4f} "
            f"| {log['train_acc'][-1]:.2f}% | {log['test_acc'][-1]:.2f}% "
            f"| {log['test_acc'][best]:.2f}% (ep {best}) | {log['time'][-1]:.1f}s |")


def print_table(title, logs):
    print(f"\n### {title}\n")
    print("| 설정 | 파라미터 | train loss | test loss | train 정확도 | test 정확도 | test 최고 | 시간 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, log in logs.items():
        print(summary_row(name, log))


def overfit(key, title, **kwargs):
    log = run(**kwargs)
    print_table(title, {key: log})
    best_loss = int(np.argmin(log["test_loss"]))
    print(f"\ntest loss 최저: epoch {best_loss} ({log['test_loss'][best_loss]:.4f}), "
          f"train 정확도 100% 처음 도달: "
          f"{next((i for i, a in enumerate(log['train_acc']) if a == 100), '없음')}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for split in ("train", "test"):
        ax1.plot(log[f"{split}_loss"], label=split)
        ax2.plot(log[f"{split}_acc"], label=split)
    ax1.axvline(best_loss, color="gray", ls="--", lw=1, label=f"test loss min (ep {best_loss})")
    ax2.axvline(best_loss, color="gray", ls="--", lw=1)
    ax1.set(xlabel="epoch", ylabel="loss", title=f"{title}: loss", yscale="log")
    ax2.set(xlabel="epoch", ylabel="accuracy (%)", title=f"{title}: accuracy", ylim=(85, 100.5))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(DOCS / f"hparam_{key}.png", dpi=120)


def sweep(key, label, values, epochs=20, **fixed):
    logs = {f"{label} {v}": run(epochs=epochs, **{key: v}, **fixed) for v in values}
    print_table(f"{label} 비교 ({epochs} epoch)", logs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, log in logs.items():
        ax1.plot(log["train_loss"], label=name)
        if key == "batch_size":  # 같은 epoch이어도 batch가 작으면 업데이트를 더 많이 한다
            ax2.plot(np.arange(len(log["test_acc"])) * log["updates_per_epoch"], log["test_acc"], label=name)
        else:
            ax2.plot(log["test_acc"], label=name)
    ax1.set(xlabel="epoch", ylabel="train loss", title=f"{label}: train loss", yscale="log")
    ax2.set(xlabel="updates" if key == "batch_size" else "epoch", ylabel="test accuracy (%)",
            title=f"{label}: test accuracy", ylim=(0, 100))
    if key == "batch_size":
        ax2.set_xscale("symlog", linthresh=10)
        ax2.set_xlim(left=0)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / f"hparam_{key.split('_')[0]}.png", dpi=120)


EXPERIMENTS = {
    "epochs": lambda: overfit("epochs", "60000 train, 200 epoch", epochs=200),
    "small": lambda: overfit("small", "1000 train, 500 epoch", epochs=500, n_train=1000),
    "lr": lambda: sweep("lr", "lr", [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0]),
    "batch": lambda: sweep("batch_size", "batch", [8, 32, 128, 512, 2048, 60000]),
    "hidden": lambda: sweep("hidden", "hidden", [2, 8, 32, 128, 512, 2048]),
}

if __name__ == "__main__":
    np.seterr(all="ignore")  # 발산하는 lr에서 overflow 경고가 쏟아지지 않게
    DOCS.mkdir(exist_ok=True)
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
