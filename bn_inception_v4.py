"""
Tái hiện Mục 4.2 của bài báo Batch Normalization (Ioffe & Szegedy, 2015) trên CIFAR-10/100 (bản v4).

ĐIỂM KHÁC SO VỚI BẢN TRƯỚC (rút ra từ các lần chạy trước):
  1. Dò learning rate RIÊNG cho từng loại mạng (Inception không BN, BN-Baseline, tùy chọn Inception-sigmoid)
     trên tập VALIDATION; thêm biến thể bn_tuned (BN ở lr tối ưu của chính nó).
  2. MỌI biến thể dùng cùng một lịch giảm lr (mặc định lr cuối = 2% lr đỉnh). "Giảm lr nhanh hơn" của
     Mục 4.2.1 chỉ còn là tùy chọn (--fast_decay) và là một yếu tố ablation, vì các lần chạy trước cho thấy
     lịch lr là biến gây nhiễu lớn nhất.
  3. Độ chính xác của mạng BN luôn đo bằng THỐNG KÊ QUẦN THỂ tính lại (Algorithm 2, trung bình tích lũy
     trên các batch huấn luyện) thay vì running average, để không phụ thuộc vào lr cuối. Số liệu running
     average vẫn được ghi lại để so sánh.
  4. Thêm bn_x10, bn_x15 (định vị ngưỡng chịu đựng lr của BN), bn_tuned_mods (tách tác dụng của lr khỏi
     các sửa đổi 4.2.1).
  5. Weight decay KHÔNG áp dụng cho bias và gamma/beta của BN (--wd_all để bật lại như trước).
  6. Mỗi lần chạy nổ (loss không hữu hạn) hoặc "kẹt ở mức đoán mò" sau vài epoch sẽ dừng sớm -> tiết kiệm giờ.
  7. Lưới đánh giá thưa dần (dày ở đầu để đo tốc độ, thưa ở cuối) -> chi phí đánh giá thấp hơn nhiều.
  8. Kiểm định hoán vị chính xác (p-value) cho các so sánh quan trọng; ablation có thêm "gỡ từng sửa đổi".
  9. Cache theo mã băm của TOÀN BỘ cấu hình (không theo tên) nên dừng/chạy tiếp an toàn, và các cấu hình
     trùng nhau (ví dụ bn_tuned trùng bn_baseline khi hai lr bằng nhau) chỉ chạy một lần.
 10. --estimate in ước tính số epoch cần chạy; --amp (bf16) tùy chọn để chạy nhanh hơn.

CÁC THÍ NGHIỆM (--exp): lrsweep | main | ablation | all
  lrsweep : quét lr cho Inception / BN-Baseline (/ Inception-sigmoid), chọn lr theo val, vẽ dải lr chịu được
  main    : tất cả biến thể, nhiều seed, bảng kiểu Hình 3, bảng mốc, kiểm định, ensemble, chẩn đoán, Hình 1/2
  ablation: bật từng sửa đổi của Mục 4.2.1 lên BN (add-one), tất cả, và tùy chọn gỡ từng sửa đổi (--loo)

Chạy:
  python bn_inception_v4.py --estimate --sec_per_epoch 10     # xem trước khối lượng công việc
  python bn_inception_v4.py --quick                           # kiểm tra nhanh toàn bộ pipeline
  python bn_inception_v4.py --exp lrsweep                     # bước 1
  python bn_inception_v4.py --exp main                        # bước 2 (rất nặng ở 200 epoch x 5 seed)
  python bn_inception_v4.py --exp ablation                    # bước 3
Cần: pip install torch torchvision matplotlib numpy
"""
import argparse
import contextlib
import copy
import hashlib
import itertools
import json
import math
import os
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
if device == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

QS = None            # các phân vị 15/50/85 (khởi tạo sau khi biết device)
NORM = {}            # mean/std của dataset
AMP = {"on": False}  # bf16 autocast (tùy chọn)
VAR = {}             # các cấu hình biến thể (điền trong main)


def amp_ctx():
    if AMP["on"] and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ============================================================================
# Cấu hình các biến thể
# ============================================================================
@dataclass
class Cfg:
    name: str
    bn: bool
    act: str = "relu"
    dropout: float = 0.4
    wd: float = 5e-4
    lrn: bool = True
    decay_mult: float = 1.0     # số mũ của final_lr_ratio (1 = cùng lịch với Inception)
    jitter: float = 0.4         # cường độ biến dạng quang học (brightness/contrast)
    lr_ref: str = "inc"         # lr tham chiếu: inc | bn | inc_sig
    lr_mult: float = 1.0        # hệ số nhân lên lr tham chiếu


MAIN_VARIANTS = ["inception", "inception_x5", "inception_x30", "inception_sigmoid",
                 "bn_baseline", "bn_tuned", "bn_tuned_mods",
                 "bn_x5", "bn_x10", "bn_x15", "bn_x30", "bn_x5_sigmoid"]
ABL_ADD = ["abl_nodrop", "abl_wd", "abl_nolrn", "abl_jitter", "abl_decay"]
ABL_LOO = ["loo_nodrop", "loo_wd", "loo_nolrn", "loo_jitter", "loo_decay"]
ABL_ALL = ["abl_base"] + ABL_ADD + ["abl_all"]
ABL_DESC = {
    "abl_base": "BN (lr tối ưu), tham chiếu",
    "abl_nodrop": "+ bỏ Dropout",
    "abl_wd": "+ L2 giảm 5 lần",
    "abl_nolrn": "+ bỏ LRN",
    "abl_jitter": "+ giảm biến dạng ảnh",
    "abl_decay": "+ lr giảm nhanh hơn (số mũ x2)",
    "abl_all": "+ TẤT CẢ sửa đổi",
    "loo_nodrop": "tất cả, nhưng giữ Dropout",
    "loo_wd": "tất cả, nhưng giữ L2 gốc",
    "loo_nolrn": "tất cả, nhưng giữ LRN",
    "loo_jitter": "tất cả, nhưng giữ biến dạng mạnh",
    "loo_decay": "tất cả, nhưng lr giảm như cũ",
}


def make_variants(args):
    base = dict(act="relu", dropout=0.4, wd=5e-4, lrn=True, decay_mult=1.0, jitter=0.4)
    mods = dict(dropout=0.0, wd=1e-4, lrn=False, jitter=0.1, decay_mult=args.fast_decay)   # Mục 4.2.1
    v = {}

    def add(name, bn, lr_ref="inc", lr_mult=1.0, **kw):
        v[name] = Cfg(name=name, bn=bn, lr_ref=lr_ref, lr_mult=lr_mult, **{**base, **kw})

    add("inception", False)
    add("inception_x5", False, lr_mult=5.0)
    add("inception_x30", False, lr_mult=30.0)
    add("inception_sigmoid", False, lr_ref="inc_sig", act="sigmoid")
    add("bn_baseline", True)                                   # BN, cùng lr với Inception (như bài báo)
    add("bn_tuned", True, lr_ref="bn")                         # BN, lr tối ưu riêng
    add("bn_tuned_mods", True, lr_ref="bn", **mods)            # BN, lr tối ưu riêng + sửa đổi 4.2.1
    for k in (5, 10, 15, 30):
        add(f"bn_x{k}", True, lr_mult=float(k), **mods)        # BN + sửa đổi 4.2.1, lr = k x lr Inception
    add("bn_x5_sigmoid", True, lr_mult=5.0, act="sigmoid", **mods)
    # ablation: xuất phát từ BN ở lr tối ưu của nó
    am = dict(dropout=0.0, wd=1e-4, lrn=False, jitter=0.1, decay_mult=2.0)
    add("abl_base", True, lr_ref="bn")
    add("abl_nodrop", True, lr_ref="bn", dropout=0.0)
    add("abl_wd", True, lr_ref="bn", wd=1e-4)
    add("abl_nolrn", True, lr_ref="bn", lrn=False)
    add("abl_jitter", True, lr_ref="bn", jitter=0.1)
    add("abl_decay", True, lr_ref="bn", decay_mult=2.0)
    add("abl_all", True, lr_ref="bn", **am)
    for key, val in (("nodrop", dict(dropout=0.4)), ("wd", dict(wd=5e-4)), ("nolrn", dict(lrn=True)),
                     ("jitter", dict(jitter=0.4)), ("decay", dict(decay_mult=1.0))):
        add(f"loo_{key}", True, lr_ref="bn", **{**am, **val})
    return v


def lr_of(cfg, LR):
    return LR[cfg.lr_ref] * cfg.lr_mult


# ============================================================================
# Mô hình: Inception thu nhỏ (5x5 được thay bằng hai lớp 3x3, như bài báo)
# ============================================================================
class ConvBlock(nn.Module):
    """Conv -> (BN) -> nonlinearity. Có BN thì bỏ bias (Mục 3.2), BN đặt TRƯỚC nonlinearity."""

    def __init__(self, cin, cout, k, cfg):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=not cfg.bn)
        self.bn = nn.BatchNorm2d(cout) if cfg.bn else nn.Identity()   # BN kiểu tích chập (Mục 3.2)
        self.act = nn.ReLU(inplace=True) if cfg.act == "relu" else nn.Sigmoid()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class InceptionModule(nn.Module):
    def __init__(self, cin, b1, b3, b5, bp, cfg):
        super().__init__()
        self.p1 = ConvBlock(cin, b1, 1, cfg)
        self.p3 = nn.Sequential(ConvBlock(cin, b3 // 2, 1, cfg), ConvBlock(b3 // 2, b3, 3, cfg))
        self.p5 = nn.Sequential(ConvBlock(cin, b5, 1, cfg), ConvBlock(b5, b5, 3, cfg), ConvBlock(b5, b5, 3, cfg))
        self.pp = nn.Sequential(nn.MaxPool2d(3, 1, 1), ConvBlock(cin, bp, 1, cfg))
        self.cout = b1 + b3 + b5 + bp

    def forward(self, x):
        return torch.cat([self.p1(x), self.p3(x), self.p5(x), self.pp(x)], dim=1)


class MiniInception(nn.Module):
    def __init__(self, cfg, num_classes=10, width=1.0, init="kaiming"):
        super().__init__()
        c = lambda n: max(8, int(round(n * width / 2)) * 2)
        c1, c2 = ConvBlock(3, c(32), 3, cfg), ConvBlock(c(32), c(64), 3, cfg)
        stem = [c1, c2]
        if cfg.lrn:
            stem.append(nn.LocalResponseNorm(5))
        stem.append(nn.MaxPool2d(2))                                    # 32 -> 16
        i1 = InceptionModule(c(64), c(32), c(32), c(16), c(16), cfg)
        i2 = InceptionModule(i1.cout, c(48), c(48), c(16), c(16), cfg)
        i3 = InceptionModule(i2.cout, c(64), c(64), c(32), c(32), cfg)
        i4 = InceptionModule(i3.cout, c(64), c(96), c(32), c(32), cfg)
        self.features = nn.Sequential(*stem, i1, i2, nn.MaxPool2d(2),   # 16 -> 8
                                      i3, i4, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.fc = nn.Linear(i4.cout, num_classes)
        self._probes = (c2, i4.p3[1])    # tuple => không đăng ký trùng module; dùng cho Hình 1
        if init == "kaiming":            # khởi tạo công bằng cho baseline không BN
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    if cfg.act == "relu":
                        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                    else:
                        nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.fc(self.drop(self.features(x)))


# ============================================================================
# Dữ liệu (toàn bộ trên GPU) và augmentation
# ============================================================================
def load_data(args):
    global QS
    QS = torch.tensor([0.15, 0.5, 0.85], device=device)
    if args.dataset == "cifar10":
        ds, mean, std, ncls = datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10
    else:
        ds, mean, std, ncls = datasets.CIFAR100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100
    NORM["mean"] = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    NORM["std"] = torch.tensor(std, device=device).view(1, 3, 1, 1)
    tr, te = ds(args.data, train=True, download=True), ds(args.data, train=False, download=True)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float().div(255.0)
    x, y = f(tr.data), torch.tensor(tr.targets)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1234))   # tách val cố định
    vi, ti = perm[:5000], perm[5000:]
    return dict(xtr=x[ti].to(device), ytr=y[ti].to(device),
                xval=x[vi].to(device), yval=y[vi].to(device),
                xte=f(te.data).to(device), yte=torch.tensor(te.targets).to(device), ncls=ncls)


def normalize(x):
    return (x - NORM["mean"]) / NORM["std"]


def augment(x, jitter):
    """Random crop (pad 4) + lật ngang + biến dạng quang học (brightness/contrast)."""
    B, C, H, W = x.shape
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (B,), device=x.device)
    ox = torch.randint(0, 9, (B,), device=x.device)
    ar = torch.arange(H, device=x.device)
    iy = (oy[:, None] + ar)[:, :, None]
    ix = (ox[:, None] + ar)[:, None, :]
    bi = torch.arange(B, device=x.device)[:, None, None]
    x = xp[bi, :, iy, ix].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    if jitter > 0:
        b = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        c = 1 + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * jitter
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x * b - m * b) * c + m * b).clamp(0, 1)
    return x


# ============================================================================
# Đánh giá và chẩn đoán
# ============================================================================
@torch.no_grad()
def predict_probs(net, x, tta=False, bs=500):
    """Xác suất softmax. tta=True: trung bình ảnh gốc và ảnh lật ("multicrop" thu nhỏ)."""
    net.eval()
    outs = []
    for i in range(0, len(x), bs):
        xb = normalize(x[i:i + bs])
        with amp_ctx():
            lg = net(xb)
            lg2 = net(xb.flip(3)) if tta else None
        p = F.softmax(lg.float(), 1)
        if tta:
            p = (p + F.softmax(lg2.float(), 1)) / 2
        outs.append(p)
    return torch.cat(outs)


def topk_acc(p, y):
    t1 = (p.argmax(1) == y).float().mean().item()
    k = min(5, p.shape[1])
    t5 = (p.topk(k, 1).indices == y[:, None]).any(1).float().mean().item()
    return t1, t5


@torch.no_grad()
def make_eval_model(net, cfg, D, n_batches, bs=256):
    """Mạng dùng để đánh giá. Mạng không BN: chính nó. Mạng BN: bản sao với thống kê QUẦN THỂ được tính lại
    bằng trung bình tích lũy trên n_batches batch huấn luyện (đúng tinh thần Algorithm 2)."""
    if not cfg.bn:
        return net
    m = copy.deepcopy(net)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()
    for _ in range(n_batches):
        idx = torch.randint(0, len(D["xtr"]), (bs,), device=device)
        with amp_ctx():
            m(normalize(augment(D["xtr"][idx], cfg.jitter)))
    m.eval()
    return m


@torch.no_grad()
def probe_percentiles(net, probe_x):
    """Phân vị 15/50/85 của đầu vào nonlinearity (1 kênh) tại 2 lớp: nông và sâu (kiểu Hình 1b,c)."""
    net.eval()
    out, handles = {}, []

    def mk(key):
        def hook(mod, inp, outp):
            v = outp[:, 0].flatten().float()
            v = v[::max(1, v.numel() // 200000)]
            out[key] = torch.quantile(v, QS).tolist()
        return hook

    for key, blk in zip(("early", "deep"), net._probes):
        handles.append(blk.bn.register_forward_hook(mk(key)))
    net(probe_x)
    for h in handles:
        h.remove()
    return out


def weight_norm(net):
    return torch.sqrt(sum(p.detach().float().pow(2).sum() for p in net.parameters() if p.dim() > 1)).item()


def grad_norm(net):
    sq = torch.zeros((), device=device)
    for p in net.parameters():
        if p.grad is not None:
            sq += p.grad.float().pow(2).sum()
    return sq.sqrt().item()


# ============================================================================
# Huấn luyện một lần chạy (có cache)
# ============================================================================
def make_grid(total, args):
    dense = set(range(0, min(args.dense_until, total) + 1, args.eval_every))
    late = {s for s in range(0, total + 1, args.eval_every_late) if s > args.dense_until}
    return sorted(dense | late | {total})


def run_key(cfg, lr0, epochs, seed, args):
    payload = dict(ds=args.dataset, bn=cfg.bn, act=cfg.act, dr=cfg.dropout, wd=cfg.wd, lrn=cfg.lrn,
                   dm=cfg.decay_mult, jit=cfg.jitter, lr=round(float(lr0), 8), ep=epochs, seed=seed,
                   fr=args.final_lr_ratio, w=args.width, b=args.batch, init=args.init,
                   ev=[args.eval_every, args.eval_every_late, args.dense_until],
                   rb=[args.recal_batches, args.final_recal_batches], amp=AMP["on"],
                   warm=args.warmup_epochs, wdall=args.wd_all, stuck=args.stuck_epochs, ver=4)
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:14]


def run_one(cfg, lr0, epochs, seed, D, args):
    key = run_key(cfg, lr0, epochs, seed, args)
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
    jpath = os.path.join(args.out, "runs", key + ".json")
    if os.path.exists(jpath) and not args.force:
        with open(jpath, encoding="utf-8") as f:
            return json.load(f)

    nan, ncls = math.nan, D["ncls"]
    chance = 1.0 / ncls
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MiniInception(cfg, ncls, args.width, args.init).to(device)
    if args.wd_all:
        groups = [{"params": list(net.parameters()), "weight_decay": cfg.wd}]
    else:   # không áp weight decay lên bias và gamma/beta của BN
        groups = [{"params": [p for p in net.parameters() if p.dim() > 1], "weight_decay": cfg.wd},
                  {"params": [p for p in net.parameters() if p.dim() <= 1], "weight_decay": 0.0}]
    opt = torch.optim.SGD(groups, lr=lr0, momentum=0.9)

    steps_per_epoch = len(D["xtr"]) // args.batch
    total = epochs * steps_per_epoch
    decay_total = args.final_lr_ratio ** cfg.decay_mult
    warm = int(args.warmup_epochs * steps_per_epoch)
    grid = make_grid(total, args)
    grid_set = set(grid)
    stuck_epoch = args.stuck_epochs if (args.stuck_epochs and args.stuck_epochs < epochs) else None
    probe_x = normalize(D["xtr"][:1000])
    xtr, ytr = D["xtr"], D["ytr"]

    keys = ["steps", "test_top1", "test_top5", "val_top1", "train_loss", "wnorm", "gnorm", "pct_early", "pct_deep"]
    rec = {k: [] for k in keys}
    rec.update(failed=None, fail_step=None, name=cfg.name, lr0=float(lr0), seed=seed, epochs=epochs,
               final_lr=float(lr0) * decay_total, probs_path=None, key=key)

    def record(step, tl, gn):
        m = make_eval_model(net, cfg, D, args.recal_batches)
        t1, t5 = topk_acc(predict_probs(m, D["xte"]), D["yte"])
        v1 = topk_acc(predict_probs(m, D["xval"]), D["yval"])[0]
        pc = probe_percentiles(m, probe_x)
        rec["steps"].append(step)
        rec["test_top1"].append(t1)
        rec["test_top5"].append(t5)
        rec["val_top1"].append(v1)
        rec["train_loss"].append(tl)
        rec["wnorm"].append(weight_norm(net))
        rec["gnorm"].append(gn)
        rec["pct_early"].append(pc["early"])
        rec["pct_deep"].append(pc["deep"])

    record(0, nan, nan)
    step, n_acc, gn, t0 = 0, 0, nan, time.time()
    loss_sum = torch.zeros((), device=device)
    print_every = max(1, epochs // 20)
    for epoch in range(epochs):
        perm = torch.randperm(len(xtr), device=device)         # trộn lại toàn bộ dữ liệu mỗi epoch
        for i in range(steps_per_epoch):
            net.train()
            lr = lr0 * decay_total ** (step / total)            # suy giảm lr theo hàm mũ
            if warm and step < warm:
                lr *= (step + 1) / warm
            for g in opt.param_groups:
                g["lr"] = lr
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x = normalize(augment(xtr[idx], cfg.jitter))
            with amp_ctx():
                out = net(x)
            loss = F.cross_entropy(out.float(), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            log_now = (step + 1) in grid_set
            if log_now:
                gn = grad_norm(net)
            opt.step()
            step += 1
            n_acc += 1
            loss_sum += loss.detach()
            if log_now:
                tl = (loss_sum / n_acc).item()
                loss_sum.zero_()
                n_acc = 0
                if not (math.isfinite(tl) and math.isfinite(gn) and math.isfinite(weight_norm(net))):
                    rec["failed"], rec["fail_step"] = "diverged", step
                    break
                record(step, tl, gn)
        if rec["failed"]:
            print(f"    [{cfg.name} s{seed}] NỔ (loss không hữu hạn) ở bước {step} (epoch {epoch + 1}), dừng sớm")
            break
        if stuck_epoch and epoch + 1 == stuck_epoch and max(rec["test_top1"]) < chance + 0.03:
            rec["failed"], rec["fail_step"] = "stuck", step
            print(f"    [{cfg.name} s{seed}] KẸT ở mức đoán mò sau {epoch + 1} epoch, dừng sớm")
            break
        if (epoch + 1) % print_every == 0 or epoch + 1 == epochs:
            print(f"    [{cfg.name} s{seed}] epoch {epoch + 1:3d}/{epochs} loss {rec['train_loss'][-1]:.3f} "
                  f"test {rec['test_top1'][-1]:.4f} val {rec['val_top1'][-1]:.4f} lr {lr:.5f} "
                  f"({(time.time() - t0) / (epoch + 1):.1f}s/epoch)")

    if rec["failed"]:                    # điền phần còn lại của lưới bằng mức đoán mò
        for s in grid[len(rec["steps"]):]:
            rec["steps"].append(s)
            rec["test_top1"].append(chance)
            rec["val_top1"].append(chance)
            rec["test_top5"].append(min(5, ncls) / ncls)
            for k in ("train_loss", "wnorm", "gnorm"):
                rec[k].append(nan)
            rec["pct_early"].append([nan] * 3)
            rec["pct_deep"].append([nan] * 3)
        rec.update(final_top1=chance, final_top5=min(5, ncls) / ncls, final_top1_tta=chance,
                   final_top5_tta=chance, final_top1_running=chance)
    else:
        m = make_eval_model(net, cfg, D, args.final_recal_batches)
        p, pt = predict_probs(m, D["xte"]), predict_probs(m, D["xte"], tta=True)
        rec["final_top1"], rec["final_top5"] = topk_acc(p, D["yte"])
        rec["final_top1_tta"], rec["final_top5_tta"] = topk_acc(pt, D["yte"])
        rec["final_top1_running"] = topk_acc(predict_probs(net, D["xte"]), D["yte"])[0]
        ppath = os.path.join(args.out, "runs", key + "_probs.npy")
        np.save(ppath, torch.stack([p, pt]).cpu().numpy().astype(np.float16))
        rec["probs_path"] = ppath
    rec["sec_per_epoch"] = (time.time() - t0) / max(1, epochs)

    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return rec


# ============================================================================
# Tiện ích báo cáo
# ============================================================================
def nanmean(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(a, axis=axis)


def stack(rs, key):
    return np.array([np.array(r[key], dtype=float) for r in rs])


def first_step(steps, accs, thr):
    for s, a in zip(steps, accs):
        if a >= thr:
            return s
    return None


def mean_reach(rs, thr):
    ok = [x for x in (first_step(r["steps"], r["test_top1"], thr) for r in rs) if x is not None]
    return (float(np.mean(ok)) if ok else None), len(ok)


def fmt_reach(rs, thr):
    m, k = mean_reach(rs, thr)
    return f"- (0/{len(rs)})" if m is None else f"{m:,.0f} ({k}/{len(rs)})"


def pm(vals):
    return f"{float(np.mean(vals)) * 100:.2f} ± {float(np.std(vals)) * 100:.2f}%"


def perm_test(a, b):
    """Kiểm định hoán vị hai phía cho chênh lệch trung bình (chính xác nếu số tổ hợp nhỏ, ngược lại Monte Carlo)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, m = len(a), len(b)
    allv = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    if math.comb(n + m, n) <= 200000:
        cnt = tot = 0
        for idx in itertools.combinations(range(n + m), n):
            mask = np.zeros(n + m, bool)
            mask[list(idx)] = True
            cnt += abs(allv[mask].mean() - allv[~mask].mean()) >= obs - 1e-12
            tot += 1
        return cnt / tot
    rng = np.random.default_rng(0)
    cnt = 0
    for _ in range(20000):
        pm_ = rng.permutation(allv)
        cnt += abs(pm_[:n].mean() - pm_[n:].mean()) >= obs - 1e-12
    return (cnt + 1) / 20001


def emit(lines, args):
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    with open(os.path.join(args.out, "summary.md"), "a", encoding="utf-8") as f:
        f.write(text + "\n")


def get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def line_style(name):
    return "-" if VAR[name].bn else "--"


def milestones(args):
    if args.milestones:
        return args.milestones
    return [0.5, 0.6, 0.7, 0.8, 0.85, 0.9] if args.dataset == "cifar10" else [0.2, 0.3, 0.4, 0.5, 0.6]


def fail_counts(rs):
    return sum(r["failed"] == "diverged" for r in rs), sum(r["failed"] == "stuck" for r in rs)


# ============================================================================
# Thí nghiệm 1: quét learning rate, chọn lr RIÊNG cho từng loại mạng (theo tập validation)
# ============================================================================
def exp_lrsweep(D, args):
    print(f"\n##### LR SWEEP ({args.sweep_epochs} epoch, {args.sweep_seeds} seed; chọn theo validation) #####")
    targets = [("inception", "inc", args.sweep_lrs), ("bn_baseline", "bn", args.sweep_lrs)]
    if args.tune_sigmoid:
        targets.append(("inception_sigmoid", "inc_sig", args.sigmoid_lrs))
    res = {}
    for name, ref, lrs in targets:
        res[name] = {}
        for lr in lrs:
            print(f"\n=== {name}, lr = {lr:g} ===")
            rs = [run_one(VAR[name], lr, args.sweep_epochs, s, D, args) for s in range(args.sweep_seeds)]
            res[name][lr] = dict(val=[r["val_top1"][-1] for r in rs], test=[r["final_top1"] for r in rs],
                                 nd=fail_counts(rs))
    best, notes = {}, []
    for name, ref, lrs in targets:
        best[ref] = max(lrs, key=lambda l: float(np.mean(res[name][l]["val"])))
    if "inc_sig" in best:
        v = float(np.mean(res["inception_sigmoid"][best["inc_sig"]]["val"]))
        if v < 1.0 / D["ncls"] + 0.03:
            best["inc_sig"] = best["inc"]
            notes.append("Inception-sigmoid không học được ở BẤT KỲ lr nào trong lưới -> dùng lr của Inception.")

    md = [f"## Quét learning rate ({args.sweep_epochs} epoch, {args.sweep_seeds} seed)", ""]
    for name, ref, lrs in targets:
        md += [f"### {name}", "", "| lr | Val acc | Test acc | Nổ / Kẹt (số seed) |", "|---|---|---|---|"]
        for lr in lrs:
            r = res[name][lr]
            mark = "  <= chọn" if lr == best[ref] else ""
            md.append(f"| {lr:g} | {pm(r['val'])} | {pm(r['test'])} | {r['nd'][0]} / {r['nd'][1]}{mark} |")
        md.append("")
    md += [f"=> lr chọn: Inception = {best['inc']:g}, BN = {best['bn']:g}"
           + (f", Inception-sigmoid = {best['inc_sig']:g}" if "inc_sig" in best else "")] + notes
    emit(md, args)

    with open(os.path.join(args.out, "lr_tuning.json"), "w", encoding="utf-8") as f:
        json.dump(best, f)
    plt = get_plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, key in enumerate(("val", "test")):
        for (name, ref, lrs), c in zip(targets, ("k", "r", "c")):
            mm = np.array([np.mean(res[name][l][key]) for l in lrs])
            sd = np.array([np.std(res[name][l][key]) for l in lrs])
            ax[k].semilogx(lrs, mm, "o-", color=c, label=name)
            ax[k].fill_between(lrs, mm - sd, mm + sd, color=c, alpha=0.15)
            ax[k].axvline(best[ref], color=c, ls=":", lw=1)
        ax[k].set_xlabel("learning rate")
        ax[k].set_ylabel("Validation accuracy" if key == "val" else "Test accuracy")
        ax[k].set_title("Chọn lr theo validation" if key == "val" else "Test (chỉ để tham khảo)")
        ax[k].grid(alpha=0.3)
        ax[k].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_lrsweep.png"), dpi=150)
    plt.close()
    return best


def resolve_lrs(D, args):
    LR = {}
    path = os.path.join(args.out, "lr_tuning.json")
    need = ["inc", "bn"]
    if os.path.exists(path) and not args.force:
        with open(path, encoding="utf-8") as f:
            LR.update(json.load(f))
    manual = {}
    if args.lr_inception is not None:
        manual["inc"] = args.lr_inception
    if args.lr_bn is not None:
        manual["bn"] = args.lr_bn
    if args.lr_sigmoid is not None:
        manual["inc_sig"] = args.lr_sigmoid
    if any(k not in LR and k not in manual for k in need):
        LR.update(exp_lrsweep(D, args))
    LR.update(manual)
    LR.setdefault("inc_sig", LR["inc"])
    return LR


# ============================================================================
# Thí nghiệm 2: so sánh chính
# ============================================================================
def exp_main(D, args, LR):
    print(f"\n##### MAIN ({args.seeds} seed, {args.epochs} epoch) #####")
    runs = {}
    for name in args.variants:
        cfg = VAR[name]
        lr0 = lr_of(cfg, LR)
        print(f"\n=== {name} (lr đỉnh = {lr0:g}, bn = {cfg.bn}, act = {cfg.act}) ===")
        runs[name] = [run_one(cfg, lr0, args.epochs, s, D, args) for s in range(args.seeds)]
    report_main(runs, D, args, LR)
    return runs


def sig_md(runs, ref, key="final_top1"):
    if ref not in runs:
        return []
    a = [r[key] for r in runs[ref]]
    md = [f"### So với `{ref}` (kiểm định hoán vị chính xác, chưa hiệu chỉnh đa so sánh)", "",
          f"| Model | Δ final acc (điểm %) | p |", "|---|---|---|"]
    for n, rs in runs.items():
        if n != ref:
            b = [r[key] for r in rs]
            md.append(f"| {n} | {(np.mean(b) - np.mean(a)) * 100:+.2f} | {perm_test(a, b):.3f} |")
    return md + [""]


def report_main(runs, D, args, LR):
    plt = get_plt()
    names = list(runs)
    S = len(runs[names[0]])
    steps = np.array(runs[names[0]][0]["steps"])
    ms = milestones(args)
    show5 = D["ncls"] > 10
    inc = runs.get("inception")
    ok_inc = [r for r in inc if r["failed"] is None] if inc else []
    target = min(r["final_top1"] for r in ok_inc) if ok_inc else None
    m_inc = mean_reach(inc, target)[0] if (inc and target is not None) else None

    md = [f"## Kết quả chính ({args.dataset}, {S} seed, {args.epochs} epoch)",
          f"lr chọn: Inception = {LR['inc']:g}, BN = {LR['bn']:g}, Inception-sigmoid = {LR['inc_sig']:g}", ""]
    md += ["### Bảng kiểu Hình 3. Final acc của mạng BN đo bằng thống kê quần thể tính lại (Algorithm 2)",
           f"Mốc 'Steps to' = final acc của seed Inception TỆ NHẤT" + (f" ({target:.2%})" if target else ""), ""]
    head = "| Model | lr đỉnh | lr cuối | Final acc | Final acc (running avg) |" + (" Final top-5 |" if show5 else "")
    head += " Steps to mốc | Nhanh hơn Inception | Nổ / Kẹt |"
    md += [head, "|---|---|---|---|---|" + ("---|" if show5 else "") + "---|---|---|"]
    for n, rs in runs.items():
        m, k = mean_reach(rs, target) if target is not None else (None, 0)
        sp = f"{m_inc / m:.2f}×" if (m and m_inc and k == len(rs)) else "-"
        nd, st = fail_counts(rs)
        row = (f"| {n} | {rs[0]['lr0']:g} | {rs[0]['final_lr']:.4g} | {pm([r['final_top1'] for r in rs])} | "
               f"{pm([r['final_top1_running'] for r in rs])} |")
        if show5:
            row += f" {pm([r['final_top5'] for r in rs])} |"
        row += f" {'-' if m is None else f'{m:,.0f}'} ({k}/{len(rs)}) | {sp} | {nd} / {st} |"
        md.append(row)

    md += ["", "### Số bước để đạt các mốc độ chính xác (trung bình các seed đạt được; k/S = số seed đạt)", "",
           "| Model | " + " | ".join(f"{m:.0%}" for m in ms) + " |", "|---|" + "---|" * len(ms)]
    for n, rs in runs.items():
        md.append(f"| {n} | " + " | ".join(fmt_reach(rs, m) for m in ms) + " |")
    if inc:
        md += ["", "### Hệ số nhanh hơn Inception tại từng mốc (chỉ tính khi mọi seed của cả hai đều đạt mốc)", "",
               "| Model | " + " | ".join(f"{m:.0%}" for m in ms) + " |", "|---|" + "---|" * len(ms)]
        for n, rs in runs.items():
            cells = []
            for m in ms:
                a, ka = mean_reach(inc, m)
                b, kb = mean_reach(rs, m)
                cells.append(f"{a / b:.2f}×" if (a and b and ka == len(inc) and kb == len(rs)) else "-")
            md.append(f"| {n} | " + " | ".join(cells) + " |")
    md.append("")
    for ref in ("inception", "bn_tuned"):
        md += sig_md(runs, ref)

    yte = D["yte"].cpu().numpy()

    def acc_np(p):
        t1 = float((p.argmax(1) == yte).mean())
        k = min(5, p.shape[1])
        t5 = float((np.argsort(p, 1)[:, -k:] == yte[:, None]).any(1).mean())
        return t1, t5

    md += ["### Single / flip-TTA ('multicrop' thu nhỏ) / Ensemble tất cả seed (kiểu Hình 4), top-1 | top-5", "",
           "| Model | #net | Single | Single + flip | Ensemble | Ensemble + flip |", "|---|---|---|---|---|---|"]
    f2 = lambda a: f"{a[0]:.2%} / {a[1]:.2%}"
    for n, rs in runs.items():
        good = [r for r in rs if r["failed"] is None and r["probs_path"]]
        if len(good) < 2:
            continue
        P = np.stack([np.load(r["probs_path"]).astype(np.float32) for r in good])      # n,2,N,C
        s = np.mean([acc_np(p[0]) for p in P], axis=0)
        st = np.mean([acc_np(p[1]) for p in P], axis=0)
        md.append(f"| {n} | {len(good)} | {f2(s)} | {f2(st)} | {f2(acc_np(P[:, 0].mean(0)))} | "
                  f"{f2(acc_np(P[:, 1].mean(0)))} |")

    md += ["", "### BN: running average (PyTorch mặc định) vs thống kê quần thể tính lại (Algorithm 2), test acc cuối", "",
           "| Model | lr cuối | Running avg | Tính lại | Chênh lệch |", "|---|---|---|---|---|"]
    for n, rs in runs.items():
        good = [r for r in rs if r["failed"] is None]
        if VAR[n].bn and good:
            a = [r["final_top1_running"] for r in good]
            b = [r["final_top1"] for r in good]
            md.append(f"| {n} | {good[0]['final_lr']:.4g} | {pm(a)} | {pm(b)} | {np.mean(b) - np.mean(a):+.2%} |")
    emit(md, args)

    # ---- Hình 2 (3 góc nhìn) ----
    cmap = plt.get_cmap("tab20")
    col = {n: cmap(i % 20) for i, n in enumerate(names)}
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.4))
    for k in range(3):
        for n in names:
            A = stack(runs[n], "test_top1")
            mm, sd = A.mean(0), A.std(0)
            x, y, s_ = (steps[1:], mm[1:], sd[1:]) if k == 1 else (steps, mm, sd)
            ax[k].plot(x, y, line_style(n), color=col[n], label=n, lw=1.4)
            ax[k].fill_between(x, y - s_, y + s_, color=col[n], alpha=0.12)
        if target:
            ax[k].axhline(target, color="gray", lw=0.6, ls="--")
        ax[k].set_xlabel("Training steps")
        ax[k].set_ylabel("Test accuracy (top-1)")
        ax[k].grid(alpha=0.3)
    ax[0].set_title(f"Hình 2: trung bình ± std trên {S} seed ({args.dataset})")
    ax[1].set_xscale("log")
    ax[1].set_title("Trục x log: giai đoạn đầu")
    top = max(np.nanmax(stack(runs[n], "test_top1").mean(0)) for n in names)
    ax[2].set_xlim(steps[-1] * 0.5, steps[-1])
    ax[2].set_ylim(max(top - 0.12, 0.0), top + 0.01)
    ax[2].set_title("Phóng to nửa sau")
    ax[0].legend(fontsize=7, loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig2_mean_std.png"), dpi=150)
    plt.close()

    # ---- Chẩn đoán ----
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.4))
    for k, (key, title) in enumerate([("train_loss", "Train loss (trung bình theo khoảng)"),
                                      ("wnorm", "Chuẩn trọng số (conv + fc)"), ("gnorm", "Chuẩn gradient")]):
        for n in names:
            ax[k].plot(steps, nanmean(stack(runs[n], key)), line_style(n), color=col[n], label=n, lw=1.2)
        ax[k].set_yscale("log")
        ax[k].set_title(title)
        ax[k].set_xlabel("Training steps")
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=6, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_diagnostics.png"), dpi=150)
    plt.close()

    # ---- Hình 1 thu nhỏ ----
    pairs = [n for n in ("inception", "bn_baseline", "bn_tuned") if n in runs]
    if pairs:
        fig, ax = plt.subplots(len(pairs), 2, figsize=(11, 3.4 * len(pairs)), squeeze=False)
        for i, n in enumerate(pairs):
            r = next((r for r in runs[n] if r["failed"] is None), runs[n][0])
            for j, (key, lab) in enumerate([("pct_early", "lớp nông (conv thứ 2)"), ("pct_deep", "lớp sâu (Inception cuối)")]):
                P = np.array(r[key], dtype=float)
                for q, ls in zip(range(3), (":", "-", ":")):
                    ax[i, j].plot(r["steps"], P[:, q], "k" + ls)
                ax[i, j].set_title(f"{n}: {lab} (phân vị 15/50/85)")
                ax[i, j].set_xlabel("Training steps")
                ax[i, j].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "fig1_percentiles.png"), dpi=150)
        plt.close()
    print("Đã lưu: fig2_mean_std.png, fig_diagnostics.png, fig1_percentiles.png trong", args.out)


# ============================================================================
# Thí nghiệm 3: ablation các sửa đổi ở Mục 4.2.1 (xuất phát từ BN ở lr tối ưu của nó)
# ============================================================================
def exp_ablation(D, args, LR):
    print(f"\n##### ABLATION ({args.abl_epochs} epoch, {args.abl_seeds} seed, lr BN = {LR['bn']:g}) #####")
    names = ABL_ALL + (ABL_LOO if args.loo else [])
    runs = {}
    for n in names:
        print(f"\n=== {n} ===")
        runs[n] = [run_one(VAR[n], lr_of(VAR[n], LR), args.abl_epochs, s, D, args) for s in range(args.abl_seeds)]
    ms = milestones(args)
    mid = ms[len(ms) // 2]
    base = [r["final_top1"] for r in runs["abl_base"]]
    md = [f"## Ablation Mục 4.2.1 ({args.abl_epochs} epoch, {args.abl_seeds} seed, lr BN = {LR['bn']:g})", "",
          f"| Cấu hình | Final acc | Δ vs tham chiếu (điểm %) | p (hoán vị) | Steps to {mid:.0%} |", "|---|---|---|---|---|"]
    for n in names:
        fin = [r["final_top1"] for r in runs[n]]
        d = "" if n == "abl_base" else f"{(np.mean(fin) - np.mean(base)) * 100:+.2f}"
        p = "" if n == "abl_base" else f"{perm_test(base, fin):.3f}"
        md.append(f"| {ABL_DESC[n]} | {pm(fin)} | {d} | {p} | {fmt_reach(runs[n], mid)} |")
    emit(md, args)
    plt = get_plt()
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(names) + 1.5))
    mm = [np.mean([r["final_top1"] for r in runs[n]]) for n in names]
    sd = [np.std([r["final_top1"] for r in runs[n]]) for n in names]
    cols = ["gray" if n in ("abl_base", "abl_all") else ("tab:blue" if n.startswith("abl") else "tab:orange") for n in names]
    ax.barh(range(len(names)), mm, xerr=sd, color=cols)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([ABL_DESC[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(max(0, min(mm) - 0.03), max(mm) + 0.01)
    ax.set_xlabel("Final test accuracy")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_ablation.png"), dpi=150)
    plt.close()


# ============================================================================
def plan(args):
    nets = 2 + (1 if args.tune_sigmoid else 0)
    sweep = (2 * len(args.sweep_lrs) + (len(args.sigmoid_lrs) if args.tune_sigmoid else 0)) * args.sweep_seeds * args.sweep_epochs
    main_ = len(args.variants) * args.seeds * args.epochs
    abl = (len(ABL_ALL) + (len(ABL_LOO) if args.loo else 0)) * args.abl_seeds * args.abl_epochs
    rows = [("lrsweep", sweep), ("main", main_), ("ablation", abl)]
    print("\nƯỚC TÍNH KHỐI LƯỢNG (cận trên, số 'epoch-run'; các lần chạy nổ/kẹt dừng sớm nên thực tế ít hơn)")
    tot = 0
    for n, e in rows:
        line = f"  {n:9s}: {e:7,d} epoch"
        if args.sec_per_epoch:
            line += f"  ~ {e * args.sec_per_epoch / 3600:6.1f} giờ"
        print(line)
        tot += e
    line = f"  {'TỔNG':9s}: {tot:7,d} epoch"
    if args.sec_per_epoch:
        line += f"  ~ {tot * args.sec_per_epoch / 3600:6.1f} giờ (với {args.sec_per_epoch:g} giây/epoch)"
    print(line + "\n")


def main():
    import sys
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", default=["all"], choices=["all", "lrsweep", "main", "ablation"])
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--width", type=float, default=1.0)
    p.add_argument("--init", default="kaiming", choices=["kaiming", "default"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--variants", nargs="+", default=MAIN_VARIANTS, choices=MAIN_VARIANTS)
    # lịch lr
    p.add_argument("--final_lr_ratio", type=float, default=0.02, help="lr cuối / lr đỉnh (chung cho mọi biến thể)")
    p.add_argument("--fast_decay", type=float, default=1.0,
                   help="số mũ giảm lr của nhóm BN+sửa đổi 4.2.1 (1 = cùng lịch; bài báo: 'nhanh gấp 6')")
    p.add_argument("--warmup_epochs", type=float, default=0.0)
    p.add_argument("--wd_all", action="store_true", help="áp weight decay cả lên bias và gamma/beta (như bản cũ)")
    # lr
    p.add_argument("--lr_inception", type=float, default=None)
    p.add_argument("--lr_bn", type=float, default=None)
    p.add_argument("--lr_sigmoid", type=float, default=None)
    p.add_argument("--sweep_lrs", nargs="+", type=float, default=[0.01, 0.03, 0.06, 0.1, 0.2, 0.3, 0.6, 1.0, 2.0])
    p.add_argument("--sigmoid_lrs", nargs="+", type=float, default=[0.03, 0.1, 0.3, 1.0, 3.0])
    p.add_argument("--tune_sigmoid", dest="tune_sigmoid", action="store_true", default=True)
    p.add_argument("--no_tune_sigmoid", dest="tune_sigmoid", action="store_false")
    p.add_argument("--sweep_epochs", type=int, default=30)
    p.add_argument("--sweep_seeds", type=int, default=2)
    # ablation
    p.add_argument("--abl_epochs", type=int, default=60)
    p.add_argument("--abl_seeds", type=int, default=3)
    p.add_argument("--loo", action="store_true", help="thêm ablation gỡ từng sửa đổi khỏi cấu hình đầy đủ")
    # đánh giá / ghi nhận
    p.add_argument("--eval_every", type=int, default=100, help="bước giữa hai lần đánh giá ở giai đoạn dày")
    p.add_argument("--dense_until", type=int, default=5000)
    p.add_argument("--eval_every_late", type=int, default=700)
    p.add_argument("--recal_batches", type=int, default=20, help="số batch tính lại thống kê BN khi đánh giá giữa chừng")
    p.add_argument("--final_recal_batches", type=int, default=100)
    p.add_argument("--stuck_epochs", type=int, default=10, help="dừng sớm nếu sau bấy nhiêu epoch vẫn ở mức đoán mò (0 = tắt)")
    p.add_argument("--milestones", nargs="+", type=float, default=None)
    p.add_argument("--amp", action="store_true", help="bf16 autocast: nhanh hơn nhưng thay đổi nhẹ số học")
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./bn_results_v4")
    p.add_argument("--force", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--sec_per_epoch", type=float, default=None)
    args = p.parse_args()

    AMP["on"] = args.amp
    VAR.clear()
    VAR.update(make_variants(args))

    if args.quick:
        args.epochs, args.seeds = 3, 2
        args.sweep_epochs, args.sweep_seeds = 2, 1
        args.sweep_lrs, args.sigmoid_lrs = [0.03, 0.3, 3.0], [0.1, 1.0]
        args.abl_epochs, args.abl_seeds = 2, 2
        args.stuck_epochs = 0
        args.out = args.out.rstrip("/") + "_quick"

    if args.estimate:
        plan(args)
        return

    exps = {"lrsweep", "main", "ablation"} if "all" in args.exp else set(args.exp)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=1)
    print("Device:", device, "| dataset:", args.dataset, "| out:", args.out, "| amp:", args.amp)
    plan(args)
    D = load_data(args)

    LR = None
    if "lrsweep" in exps:
        LR = exp_lrsweep(D, args)
        LR.update({k: v for k, v in (("inc", args.lr_inception), ("bn", args.lr_bn), ("inc_sig", args.lr_sigmoid)) if v is not None})
        LR.setdefault("inc_sig", LR["inc"])
    elif exps & {"main", "ablation"}:
        LR = resolve_lrs(D, args)
    if LR:
        print(f"\n>>> lr: Inception = {LR['inc']:g}, BN = {LR['bn']:g}, Inception-sigmoid = {LR['inc_sig']:g}")
    if "main" in exps:
        exp_main(D, args, LR)
    if "ablation" in exps:
        exp_ablation(D, args, LR)
    print("\nXong. Xem", os.path.join(args.out, "summary.md"), "và các file fig_*.png")


if __name__ == "__main__":
    main()