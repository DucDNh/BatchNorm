"""
Tái hiện Hình 1 của bài báo Batch Normalization (Ioffe & Szegedy, 2015), Mục 4.1.

Mạng: ảnh nhị phân 28x28 -> 3 lớp ẩn fully-connected (100 activation, sigmoid) -> 10 lớp đầu ra
Huấn luyện: 50 000 bước, mini-batch 60, cross-entropy.
So sánh: không BN vs có BN (BN đặt TRƯỚC sigmoid, bỏ bias vì β đã thay vai trò đó).

Hình xuất ra:
  (a) độ chính xác test theo số bước huấn luyện
  (b) phân vị 15/50/85 của đầu vào sigmoid (1 activation ở lớp ẩn cuối), mạng không BN
  (c) như (b), mạng có BN

Chạy:  python bn_mnist_figure1.py
Cần:   pip install torch torchvision matplotlib
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets

# ---------------- Cấu hình ----------------
STEPS = 50_000        # số bước huấn luyện (bài báo)
BATCH = 60            # kích thước mini-batch (bài báo)
LR = 0.1              # bài báo không nêu; hãy thử các giá trị khác nhau
INIT_STD = 0.1        # "small random Gaussian values"
EVAL_EVERY = 500      # tần suất đo accuracy và phân vị
PROBE_N = 1000        # số mẫu cố định dùng để vẽ phân phối đầu vào sigmoid
UNIT = 0              # chỉ số activation ở lớp ẩn cuối được theo dõi
SEED = 0

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Device:", device)


# ---------------- Dữ liệu ----------------
def load_mnist():
    tr = datasets.MNIST("./data", train=True, download=True)
    te = datasets.MNIST("./data", train=False, download=True)
    prep = lambda d: ((d.data.float() / 255.0) > 0.5).float().view(-1, 784)  # nhị phân hóa
    return (prep(tr).to(device), tr.targets.to(device),
            prep(te).to(device), te.targets.to(device))


# ---------------- Mô hình ----------------
class MLP(nn.Module):
    def __init__(self, use_bn):
        super().__init__()
        self.use_bn = use_bn
        self.linears = nn.ModuleList()
        self.bns = nn.ModuleList()
        d_in = 784
        for _ in range(3):
            # Mục 3.2: có BN thì bias b là thừa (bị trừ trung bình triệt tiêu)
            self.linears.append(nn.Linear(d_in, 100, bias=not use_bn))
            self.bns.append(nn.BatchNorm1d(100) if use_bn else nn.Identity())
            d_in = 100
        self.out = nn.Linear(100, 10)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=INIT_STD)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_last_pre=False):
        pre = None
        for lin, bn in zip(self.linears, self.bns):
            pre = bn(lin(x))          # đầu vào của sigmoid: BN(Wu) hoặc Wu + b
            x = torch.sigmoid(pre)
        logits = self.out(x)
        return (logits, pre) if return_last_pre else logits


# ---------------- Huấn luyện ----------------
def run(use_bn, data):
    xtr, ytr, xte, yte = data
    torch.manual_seed(SEED)
    net = MLP(use_bn).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=LR)

    g = torch.Generator(device="cpu").manual_seed(SEED)
    probe = xtr[torch.randperm(len(xtr), generator=g)[:PROBE_N].to(device)]

    steps_log, acc_log, pct_log = [], [], []
    step = 0
    while step < STEPS:
        perm = torch.randperm(len(xtr), generator=g).to(device)
        for i in range(0, len(perm) - BATCH + 1, BATCH):
            net.train()
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(net(xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            if step % EVAL_EVERY == 0:
                net.eval()  # BN dùng thống kê quần thể (running mean/var), như lúc inference
                with torch.no_grad():
                    acc = (net(xte).argmax(1) == yte).float().mean().item()
                    _, pre = net(probe, return_last_pre=True)
                    col = pre[:, UNIT]
                    q = torch.quantile(col, torch.tensor([0.15, 0.5, 0.85], device=col.device))
                steps_log.append(step)
                acc_log.append(acc)
                pct_log.append(q.cpu().numpy())
                if step % (EVAL_EVERY * 10) == 0:
                    print(f"[{'BN' if use_bn else 'no BN'}] step {step:6d}  loss {loss.item():.4f}  test acc {acc:.4f}")
            if step >= STEPS:
                break
    return np.array(steps_log), np.array(acc_log), np.array(pct_log)


# ---------------- Vẽ hình ----------------
def plot(res_no, res_bn, path="figure1_reproduction.png"):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    fig.suptitle(
        f"Learning Rate: {LR} | Step Size: {STEPS}",
        fontsize=12,
        fontweight="bold"
    )

    ax = axes[0]
    ax.plot(res_no[0], res_no[1], "k--", label="Without BN")
    ax.plot(res_bn[0], res_bn[1], "b-", label="With BN")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.7, 1.0)
    ax.set_title("(a)")
    ax.legend(loc="lower right")

    lo = min(res_no[2].min(), res_bn[2].min())
    hi = max(res_no[2].max(), res_bn[2].max())
    pad = 0.1 * (hi - lo)
    for ax, res, title in [(axes[1], res_no, "(b) Without BN"), (axes[2], res_bn, "(c) With BN")]:
        for j, ls in zip(range(3), [":", "-", ":"]):  # 15th, 50th, 85th
            ax.plot(res[0], res[2][:, j], "k" + ls if j != 1 else "k-")
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("Training steps")
        ax.set_title(title)
    axes[1].set_ylabel("Input to sigmoid (15/50/85th pct)")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print("Đã lưu:", path)
    plt.show()


def inspect_mnist(n=10):
    tr_raw = datasets.MNIST("./data", train=True, download=True)
    xtr, ytr, _, _ = load_mnist()

    fig, axes = plt.subplots(2, n, figsize=(n * 1.4, 3.2))
    for i in range(n):
        # Hàng trên: ảnh gốc thang xám 28x28
        axes[0, i].imshow(tr_raw.data[i].numpy(), cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(f"Label: {ytr[i].item()}", fontsize=9)
        axes[0, i].axis("off")

        # Hàng dưới: ảnh nhị phân sau khi qua ngưỡng > 0.5
        img_bin = xtr[i].cpu().numpy().reshape(28, 28)
        axes[1, i].imshow(img_bin, cmap="gray", vmin=0, vmax=1)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Gốc", fontsize=9)
    axes[1, 0].set_ylabel("Nhị phân", fontsize=9)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    data = load_mnist()
    res_no = run(use_bn=False, data=data)
    res_bn = run(use_bn=True, data=data)
    plot(res_no, res_bn)
