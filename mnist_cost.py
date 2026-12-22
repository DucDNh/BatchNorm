"""MNIST CPU | python mnist_cost.py --steps 50000
Cài đặt bằng python -m pip install torch torchvision numpy matplotlib
So sánh chi phí ở cùng trọng số ban đầu và cùng thứ tự mini-batch.
"""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torchvision.datasets import MNIST
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH, D, LR, INIT_STD, SEED = 60, 100, 0.1, 0.1, 0
EPS, MOMENTUM = 1e-4, 0.1
METHODS = ("BN", "ZCA")


class InverseRoot(torch.autograd.Function):
    """Tính (C + eps I)^(-1/2) cho ma trận hiệp phương sai đối xứng."""
    @staticmethod
    def forward(ctx, cov):
        eigenvalues, q = torch.linalg.eigh(cov)
        # Loại sai số âm rất nhỏ ở các trị riêng lý thuyết bằng 0.
        s = (eigenvalues.clamp_min(0) + EPS).sqrt()
        ctx.save_for_backward(q, s)
        return (q / s) @ q.T

    @staticmethod
    def backward(ctx, grad):
        # Đạo hàm phổ dạng rút gọn, tránh chia cho hiệu hai trị riêng
        # khi nhiều trị riêng trùng nhau (batch 60, số chiều 100).
        q, s = ctx.saved_tensors
        a, b = s[:, None], s[None, :]
        kernel = -1 / (a * b * (a + b))
        g = q.T @ ((grad + grad.T) * 0.5) @ q
        return q @ (kernel * g) @ q.T


class ZCA(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_cov", torch.eye(d))

    def forward(self, x):
        if self.training:
            n = x.shape[0]
            mean = x.mean(0)
            centered = x - mean
            cov = centered.T @ centered / n
            with torch.no_grad():
                self.running_mean.lerp_(mean, MOMENTUM)
                self.running_cov.lerp_(cov * (n / (n - 1)), MOMENTUM)
        else:
            centered = x - self.running_mean
            cov = self.running_cov
        return (centered @ InverseRoot.apply(cov)) * self.weight + self.bias


def normalization(method):
    if method == "BN":
        return nn.BatchNorm1d(D, eps=EPS, momentum=MOMENTUM)
    return ZCA(D)


def model(method):
    torch.manual_seed(SEED)
    layers = []
    for width in [784, D, D]:
        layers.extend([nn.Linear(width, D, bias=False), normalization(method), nn.Sigmoid()])
    layers.append(nn.Linear(D, 10))
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=INIT_STD)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return net


def load(train):
    ds = MNIST("./data", train=train, download=True)
    return (ds.data > 127).flatten(1).float(), ds.targets


def layer_time(method, features):
    # Cùng đầu vào lớp ẩn thứ nhất và cùng gradient từ phía sau.
    layer = normalization(method)
    x = features.detach().requires_grad_(True)
    grad = torch.randn(x.shape, generator=torch.Generator().manual_seed(SEED))
    times = []
    for i in range(110):
        layer.zero_grad(set_to_none=True)
        x.grad = None
        start = perf_counter()
        layer(x).backward(grad)
        elapsed = perf_counter() - start
        if i >= 10:
            times.append(elapsed * 1000)
    return float(np.median(times))


def run(method, data, args):
    x, y, xt, yt = data
    net = model(method)
    opt = torch.optim.SGD(net.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    times, history = [], []
    count = len(x) // BATCH
    warmup = min(20, args.steps // 5)
    for k in range(args.steps):
        if k % count == 0:
            order = torch.randperm(len(x), generator=gen)
        offset = k % count * BATCH
        idx = order[offset:offset+BATCH]
        xb, yb = x[idx], y[idx]
        net.train()
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(xb), yb)
        loss.backward()
        opt.step()
        times.append(1000 * (perf_counter() - start))
        if not torch.isfinite(loss):
            raise ArithmeticError(f"{method} non-finite loss at step {k+1}")
        if (k+1) % args.eval_every == 0 or k+1 == args.steps:
            net.eval()
            with torch.no_grad():
                acc = (net(xt).argmax(1) == yt).float().mean().item()
            history.append([method, k+1, sum(times)/1000, loss.item(), acc])
            print(f"{method} | step {k+1:6d} | test {acc:.2%} | train {history[-1][2]:.3f} s", flush=True)
    # Chỉ đếm mean và variance/covariance của 3 lớp (float32).
    stats = sum(t.numel()*t.element_size() for name, t in net.named_buffers()
                if name.endswith(('running_mean', 'running_var', 'running_cov')))
    return [method, np.median(times[warmup:]), sum(times)/1000, stats, acc], history


def save(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("mnist_results"))
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.threads) < 1:
        p.error("steps, eval-every and threads must be positive")
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    print(f"CPU | threads={args.threads} | batch={BATCH} | steps={args.steps} | eps={EPS}")
    data = (*load(True), *load(False))
    with torch.no_grad():
        features = model("BN")[0](data[0][:BATCH])
    summary, logs = [], []
    for method in METHODS:
        ms = layer_time(method, features)
        row, history = run(method, data, args)
        row.insert(1, ms)
        summary.append(row)
        logs.extend(history)
        save(args.out/"summary.csv", ["method","layer_fwd_bwd_ms","step_ms",
             "train_seconds","running_stats_bytes","test_accuracy"], summary)
        save(args.out/"history.csv", ["method","step","train_seconds","batch_loss","test_accuracy"], logs)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for i, (ax, label) in enumerate(zip(axes, ["One layer, forward + backward (ms)",
                                               "Training step (ms)", "Total training time (s)"]), 1):
        values = [row[i] for row in summary]
        ratio = values[1]/values[0]
        print(f"{label}: BN={values[0]:.4f}  ZCA={values[1]:.4f}  ZCA/BN={ratio:.2f}x")
        bars = ax.bar(METHODS, values, color=["#177C80","#D36136"], width=.58)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_ylim(0, max(values)*1.23)
        ax.set_title(f"{label}\nZCA / BN = {ratio:.2f}x", fontsize=11)
    fig.suptitle(f"MNIST | CPU | {args.steps:,} steps | batch {BATCH} | 3 x {D} hidden units")
    fig.savefig(args.out/"cost.png", dpi=160)
    plt.close(fig)
    print("Running statistics (bytes):", {r[0]: r[4] for r in summary})
    print("Output:", args.out.resolve())


if __name__ == "__main__":
    main()
