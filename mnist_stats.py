"""MNIST CPU. Cài bằng python -m pip install torch torchvision numpy matplotlib
python mnist_stats.py                         # đo theo mốc trên cùng trọng số
python mnist_stats.py --steps 50000           # 50.000 bước mini, đo mỗi 500 bước
python mnist_stats.py --both --steps 100      # huấn luyện riêng cả hai mô hình
"""
import argparse
import csv
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BATCH, D, LR, INIT_STD, SEED = 60, 100, 0.1, 0.1, 0
EPS = 1e-4


def load(train):
    ds = MNIST("./data", train=train, download=True)
    return (ds.data > 127).flatten(1).float(), ds.targets


def model():
    torch.manual_seed(SEED)
    layers = []
    for width in (784, D, D):
        # Cả hai nhánh dùng cùng phép BN. Số hàng đầu vào quyết định
        # phạm vi tính thống kê. Không tích lũy running stats khi đo.
        layers.extend([nn.Linear(width, D, bias=False),
                       nn.BatchNorm1d(D, eps=EPS, track_running_stats=False),
                       nn.Sigmoid()])
    layers.append(nn.Linear(D, 10))
    net = nn.Sequential(*layers)
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=INIT_STD)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return net


def update(net, opt, x, y, idx, full):
    # Chỉ thay đổi tập dùng tính thống kê. Cùng 60 nhãn cho cross-entropy.
    xb = x if full else x[idx]
    target = y[idx]
    start = perf_counter()
    opt.zero_grad(set_to_none=True)
    if full:
        # Giữ đồ thị gradient qua tất cả 60.000 ảnh ở ba lớp ẩn.
        h = xb
        for i in range(9):
            h = net[i](h)
        logits = net[9](h.index_select(0, idx))
    else:
        logits = net(xb)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    opt.step()
    seconds = perf_counter() - start
    if not torch.isfinite(loss):
        raise ArithmeticError("Non-finite loss")
    return seconds


def stats(z):
    return torch.var_mean(z, dim=0, correction=0)


def stat_ms(z, loops):
    stats(z)
    start = perf_counter()
    for _ in range(loops):
        stats(z)
    return (perf_counter() - start) * 1000 / loops


@torch.no_grad()
def evaluate(net, x, xt, yt, order=None):
    # Chính xác trên tập train ở từng lớp. Test chỉ dùng thống kê train.
    train, test = x, xt
    records = []
    for i in (0, 3, 6):
        linear, bn = net[i], net[i+1]
        z, t = linear(train), linear(test)
        var, mean = stats(z)
        if order is not None:
            # Cố định activation trước chuẩn hóa cho cả hai cách ước lượng.
            # Chia ngẫu nhiên 60.000 hàng thành 1.000 nhóm độc lập về chỉ số.
            groups = z[order].reshape(-1, BATCH, D)
            v, m = torch.var_mean(groups, dim=1, correction=0)
            mini_ms = stat_ms(groups[0], 100)
            full_ms = stat_ms(z, 1)
            records.append([i//3+1, mini_ms, full_ms,
                            (m-mean).abs().mean().item(), (v-var).abs().mean().item(),
                            mean[0].item(), m[0,0].item(), var[0].item(), v[0,0].item()])
        def transform(a):
            return torch.sigmoid(F.batch_norm(a, mean, var, bn.weight, bn.bias,
                                              training=False, eps=EPS))
        train, test = transform(z), transform(t)
    return (net[9](test).argmax(1) == yt).float().mean().item(), records


def save(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def report(out, rows, pairs):
    save(out/"statistics.csv", ["step","layer","mini_ms","full_ms","mean_MAE",
        "variance_MAE","full_mean_unit0","mini_mean_unit0","full_var_unit0","mini_var_unit0"], rows)
    save(out/"paired_steps.csv", ["step","mini_ms","full_ms"], pairs)
    a = np.array(rows)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, data, title in [(axes[0,0], a[:,2:4], "Mean + variance per layer"),
                            (axes[0,1], np.array(pairs)[:,1:], "One SGD step")]:
        values = np.median(data, axis=0)
        bars = ax.bar(["Mini (60)", "Full (60,000)"], values, color=["#117a80","#c85824"], width=.55)
        ax.set_yscale("log")
        ax.set_ylim(min(values)/3, max(values)*5)
        ax.bar_label(bars, fmt="%.4g", padding=4)
        ax.set_ylabel("Median time (ms, log scale)")
        ax.set_title(f"{title} | Full / Mini = {values[1]/values[0]:.1f}x")
        print(title, "median ms [mini, full]", values, "ratio", round(values[1]/values[0], 2))
    for ax, col, name in [(axes[1,0],4,"Mean"), (axes[1,1],5,"Variance")]:
        for layer in (1,2,3):
            s = a[a[:,1] == layer]
            ax.plot(s[:,0], s[:,col], "o-", label=f"Layer {layer}", markersize=4)
        ax.set(title=name+" estimation error", xlabel="Mini-batch training step", ylabel="Mean absolute error")
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("MNIST | Same weights at each checkpoint | CPU")
    fig.savefig(out/"comparison.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--both", action="store_true", help="Also train a separate full-statistics network")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if min(args.threads, args.steps, args.eval_every) < 1:
        p.error("Use positive integers")
    torch.set_num_threads(args.threads)
    out = args.out or Path("stats_both" if args.both else "stats_paired")
    out.mkdir(parents=True, exist_ok=True)
    x, y = load(True)
    xt, yt = load(False)
    net = model()
    nets = [net, deepcopy(net)] if args.both else [net]
    opts = [torch.optim.SGD(n.parameters(), lr=LR) for n in nets]
    rng = torch.Generator().manual_seed(SEED)
    probe = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED+1))
    rows, pairs, history = [], [], []
    totals = [0.0]*len(nets)
    count = len(x)//BATCH
    print(f"CPU threads={args.threads}, train={len(x)}, batch={BATCH}, both={args.both}")
    # Khởi động trên bản sao, không thay đổi mạng đang học.
    for full in (False, True):
        tmp = deepcopy(net)
        update(tmp, torch.optim.SGD(tmp.parameters(), lr=LR), x, y, probe[:BATCH], full)
    for step in range(args.steps+1):
        if step % count == 0:
            perm = torch.randperm(len(x), generator=rng)
        off = step % count * BATCH
        idx = perm[off:off+BATCH]
        if step % args.eval_every == 0 or step == args.steps:
            # Hai bước thử bắt đầu từ cùng trạng thái, không cập nhật net.
            times = [0.,0.]
            for full in ((False,True) if len(pairs)%2 == 0 else (True,False)):
                tmp = deepcopy(net)
                opt = torch.optim.SGD(tmp.parameters(), lr=LR)
                times[full] = 1000*update(tmp, opt, x, y, idx, full)
            pairs.append([step,*times])
            for j, n in enumerate(nets):
                acc, metrics = evaluate(n, x, xt, yt, probe if j == 0 else None)
                rows.extend([[step,*r] for r in metrics])
                method = ["Mini","Full"][j]
                history.append([step,method,totals[j],acc])
                print(f"{step:6d} {method} | train {totals[j]:.3f} s | test {acc:.2%}", flush=True)
            save(out/"training.csv", ["step","method","train_seconds","test_accuracy"], history)
        if step == args.steps:
            break
        for j, (n, opt) in enumerate(zip(nets,opts)):
            totals[j] += update(n, opt, x, y, idx, bool(j))
    report(out, rows, pairs)
    print("Output:", out.resolve())


if __name__ == "__main__":
    main()
