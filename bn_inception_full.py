"""
Tái hiện mở rộng Mục 4.2 của bài báo Batch Normalization (Ioffe & Szegedy, 2015)
trên CIFAR-10 / CIFAR-100 (thay cho ImageNet).

CÁC THÍ NGHIỆM (chọn bằng --exp, mặc định chạy tất cả):
  lrsearch : dò learning rate cho baseline Inception trên TẬP VALIDATION (45k train / 5k val)
  main     : 8 biến thể (Inception, BN-Baseline, BN-x5, BN-x30, các bản sigmoid, x5/x30 không BN)
             nhiều seed, vẽ trung bình ± độ lệch chuẩn (kiểu Hình 2), bảng nhiều mốc (kiểu Hình 3),
             ensemble + "multicrop" lật ảnh (kiểu Hình 4), chẩn đoán (loss, weight norm, grad norm),
             phân vị đầu vào nonlinearity (kiểu Hình 1), độ lệch train/eval của BN (recalibration)
  lrsweep  : quét learning rate trên nhiều bậc độ lớn, có BN vs không BN (Mục 3.3)
  ablation : bật từng sửa đổi của Mục 4.2.1 lên bn_baseline (add-one), và tùy chọn gỡ từng sửa đổi
             khỏi bn_x5 (leave-one-out, --loo)

Mọi lần chạy được cache vào <out>/runs/*.json nên có thể dừng và chạy tiếp (dùng --force để chạy lại).

Chạy thử nhanh (kiểm tra mọi thứ hoạt động, vài phút):   python bn_inception_full.py --quick
Chạy đầy đủ:                                              python bn_inception_full.py
Chỉ một phần:                                             python bn_inception_full.py --exp main --seeds 5
Cần:  pip install torch torchvision matplotlib numpy
"""
import argparse
import copy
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

QS = None          # các phân vị 15/50/85 (khởi tạo sau khi biết device)
NORM = {}          # mean/std của dataset


# ============================================================================
# Cấu hình các biến thể
# ============================================================================
@dataclass
class Cfg:
    name: str
    bn: bool
    lr_mult: float = 1.0
    act: str = "relu"
    dropout: float = 0.4
    wd: float = 5e-4
    lrn: bool = True
    decay_mult: float = 1.0     # lr giảm nhanh gấp bao nhiêu lần (số mũ của hệ số suy giảm)
    jitter: float = 0.4         # cường độ biến dạng quang học (brightness/contrast)


def make_variants():
    inc = dict(bn=False, lr_mult=1.0, act="relu", dropout=0.4, wd=5e-4, lrn=True, decay_mult=1.0, jitter=0.4)
    bn_base = {**inc, "bn": True}
    bnmod = dict(bn=True, lr_mult=5.0, act="relu", dropout=0.0, wd=1e-4, lrn=False, decay_mult=6.0, jitter=0.1)
    v = {}

    def add(name, **kw):
        v[name] = Cfg(name, **kw)

    add("inception", **inc)
    add("inception_x5", **{**inc, "lr_mult": 5.0})
    add("inception_x30", **{**inc, "lr_mult": 30.0})
    add("inception_sigmoid", **{**inc, "act": "sigmoid"})
    add("bn_baseline", **bn_base)
    add("bn_x5", **bnmod)
    add("bn_x30", **{**bnmod, "lr_mult": 30.0})
    add("bn_x5_sigmoid", **{**bnmod, "act": "sigmoid"})
    # ablation kiểu "thêm một sửa đổi" lên bn_baseline
    add("abl_lr5", **{**bn_base, "lr_mult": 5.0})
    add("abl_nodrop", **{**bn_base, "dropout": 0.0})
    add("abl_wd", **{**bn_base, "wd": 1e-4})
    add("abl_decay6", **{**bn_base, "decay_mult": 6.0})
    add("abl_nolrn", **{**bn_base, "lrn": False})
    add("abl_jitter", **{**bn_base, "jitter": 0.1})
    # ablation kiểu "gỡ một sửa đổi" khỏi bn_x5
    add("loo_lr", **{**bnmod, "lr_mult": 1.0})
    add("loo_drop", **{**bnmod, "dropout": 0.4})
    add("loo_wd", **{**bnmod, "wd": 5e-4})
    add("loo_decay", **{**bnmod, "decay_mult": 1.0})
    add("loo_lrn", **{**bnmod, "lrn": True})
    add("loo_jitter", **{**bnmod, "jitter": 0.4})
    return v


VAR = make_variants()
MAIN_VARIANTS = ["inception", "inception_x5", "inception_x30", "inception_sigmoid",
                 "bn_baseline", "bn_x5", "bn_x30", "bn_x5_sigmoid"]
ABL_ADD = ["abl_lr5", "abl_nodrop", "abl_wd", "abl_decay6", "abl_nolrn", "abl_jitter"]
ABL_LOO = ["loo_lr", "loo_drop", "loo_wd", "loo_decay", "loo_lrn", "loo_jitter"]
ABL_DESC = {
    "bn_baseline": "bn_baseline (tham chiếu)",
    "abl_lr5": "+ lr x5",
    "abl_nodrop": "+ bỏ Dropout",
    "abl_wd": "+ L2 giảm 5 lần",
    "abl_decay6": "+ lr giảm nhanh hơn",
    "abl_nolrn": "+ bỏ LRN",
    "abl_jitter": "+ giảm biến dạng ảnh",
    "bn_x5": "bn_x5 (đủ mọi sửa đổi)",
    "loo_lr": "bn_x5 - lr x5",
    "loo_drop": "bn_x5 - (thêm lại Dropout)",
    "loo_wd": "bn_x5 - (L2 gốc)",
    "loo_decay": "bn_x5 - (lr giảm chậm)",
    "loo_lrn": "bn_x5 - (thêm lại LRN)",
    "loo_jitter": "bn_x5 - (biến dạng mạnh)",
}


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
        # Hai điểm quan sát phân phối đầu vào nonlinearity (tuple => không đăng ký trùng module)
        self._probes = (c2, i4.p3[1])
        # Khởi tạo công bằng cho baseline không BN: PyTorch mặc định làm tín hiệu co dần qua mạng sâu
        # nên Inception không BN gần như không học được ở vài epoch đầu. Dùng He/Glorot cho mọi biến thể.
        if init == "kaiming":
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
        p = F.softmax(net(xb), 1)
        if tta:
            p = (p + F.softmax(net(xb.flip(3)), 1)) / 2
        outs.append(p)
    return torch.cat(outs)


def topk_acc(p, y):
    t1 = (p.argmax(1) == y).float().mean().item()
    k = min(5, p.shape[1])
    t5 = (p.topk(k, 1).indices == y[:, None]).any(1).float().mean().item()
    return t1, t5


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


@torch.no_grad()
def recal_top1(net, D, jitter, n_batches=40, bs=256):
    """Tính lại thống kê quần thể của BN bằng trung bình tích lũy trên các batch huấn luyện
    (đúng tinh thần Algorithm 2), rồi đo độ chính xác test. So với running average đang dùng."""
    m = copy.deepcopy(net)
    m.eval()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()
    for _ in range(n_batches):
        idx = torch.randint(0, len(D["xtr"]), (bs,), device=device)
        m(normalize(augment(D["xtr"][idx], jitter)))
    return topk_acc(predict_probs(m, D["xte"]), D["yte"])[0]


# ============================================================================
# Huấn luyện một lần chạy (có cache)
# ============================================================================
def run_key(cfg, lr_base, epochs, seed, args):
    dm = f"_dm{cfg.decay_mult:g}" if args.fast_decay != 6.0 else ""
    return (f"{args.dataset}_{cfg.name}_lr{lr_base:g}_e{epochs}_s{seed}_ev{args.eval_every}"
            f"_fr{args.final_lr_ratio:g}_w{args.width:g}_b{args.batch}_i{args.init}{dm}")


def run_one(cfg, lr_base, epochs, seed, D, args):
    key = run_key(cfg, lr_base, epochs, seed, args)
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
    lr0 = lr_base * cfg.lr_mult
    opt = torch.optim.SGD(net.parameters(), lr=lr0, momentum=0.9, weight_decay=cfg.wd)
    steps_per_epoch = len(D["xtr"]) // args.batch
    total = epochs * steps_per_epoch
    decay_total = args.final_lr_ratio ** cfg.decay_mult       # hệ số lr ở cuối quá trình huấn luyện
    probe_x = normalize(D["xtr"][:1000])

    grid = [0] + list(range(args.eval_every, total + 1, args.eval_every))
    if grid[-1] != total:
        grid.append(total)

    keys = ["steps", "test_top1", "test_top5", "val_top1", "train_loss", "wnorm", "gnorm", "pct_early", "pct_deep"]
    rec = {k: [] for k in keys}
    rec.update(recal_steps=[], recal_top1=[], diverged=False, div_step=None, name=cfg.name,
               lr=lr0, seed=seed, epochs=epochs, probs_path=None)

    def record(step, tl, gn, force_recal=False):
        p = predict_probs(net, D["xte"])
        t1, t5 = topk_acc(p, D["yte"])
        v1 = topk_acc(predict_probs(net, D["xval"]), D["yval"])[0]
        pc = probe_percentiles(net, probe_x)
        rec["steps"].append(step)
        rec["test_top1"].append(t1)
        rec["test_top5"].append(t5)
        rec["val_top1"].append(v1)
        rec["train_loss"].append(tl)
        rec["wnorm"].append(weight_norm(net))
        rec["gnorm"].append(gn)
        rec["pct_early"].append(pc["early"])
        rec["pct_deep"].append(pc["deep"])
        if cfg.bn and (force_recal or (len(rec["steps"]) - 1) % args.recal_every == 0):
            rec["recal_steps"].append(step)
            rec["recal_top1"].append(recal_top1(net, D, cfg.jitter))

    record(0, nan, nan)
    step, n_acc, loss_sum, gn, t0 = 0, 0, torch.zeros((), device=device), nan, time.time()
    xtr, ytr = D["xtr"], D["ytr"]
    for epoch in range(epochs):
        perm = torch.randperm(len(xtr), device=device)         # trộn lại toàn bộ dữ liệu mỗi epoch
        for i in range(steps_per_epoch):
            net.train()
            lr = lr0 * decay_total ** (step / total)            # suy giảm lr theo hàm mũ
            for g in opt.param_groups:
                g["lr"] = lr
            idx = perm[i * args.batch:(i + 1) * args.batch]
            loss = F.cross_entropy(net(normalize(augment(xtr[idx], cfg.jitter))), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            log_now = ((step + 1) % args.eval_every == 0) or (step + 1 == total)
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
                    rec["diverged"], rec["div_step"] = True, step
                    break
                record(step, tl, gn, force_recal=(step == total))
        if rec["diverged"]:
            print(f"    [{cfg.name} s{seed}] PHÁT TÁN ở bước {rec['div_step']} (epoch {epoch + 1})")
            break
        print(f"    [{cfg.name} s{seed}] epoch {epoch + 1:2d}/{epochs} loss {rec['train_loss'][-1]:.3f} "
              f"test {rec['test_top1'][-1]:.4f} val {rec['val_top1'][-1]:.4f} lr {lr:.5f} ({time.time() - t0:.0f}s)")

    if rec["diverged"]:                    # điền phần còn lại của lưới bằng mức đoán mò
        for s in grid[len(rec["steps"]):]:
            rec["steps"].append(s)
            rec["test_top1"].append(chance)
            rec["val_top1"].append(chance)
            rec["test_top5"].append(min(5, ncls) / ncls)
            for k in ("train_loss", "wnorm", "gnorm"):
                rec[k].append(nan)
            rec["pct_early"].append([nan] * 3)
            rec["pct_deep"].append([nan] * 3)
        rec.update(final_top1=chance, final_top5=min(5, ncls) / ncls, final_top1_tta=chance, final_top5_tta=chance)
    else:
        p, pt = predict_probs(net, D["xte"]), predict_probs(net, D["xte"], tta=True)
        rec["final_top1"], rec["final_top5"] = topk_acc(p, D["yte"])
        rec["final_top1_tta"], rec["final_top5_tta"] = topk_acc(pt, D["yte"])
        ppath = os.path.join(args.out, "runs", key + "_probs.npy")
        np.save(ppath, torch.stack([p, pt]).cpu().numpy().astype(np.float16))
        rec["probs_path"] = ppath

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


def nanstd(a, axis=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanstd(a, axis=axis)


def stack(rs, key):
    return np.array([np.array(r[key], dtype=float) for r in rs])


def first_step(steps, accs, thr):
    for s, a in zip(steps, accs):
        if a >= thr:
            return s
    return None


def fmt_reach(vals):
    ok = [v for v in vals if v is not None]
    if not ok:
        return f"- (0/{len(vals)})"
    return f"{np.mean(ok):,.0f} ({len(ok)}/{len(vals)})"


def pm(vals, pct=True):
    m, s = float(np.mean(vals)), float(np.std(vals))
    return f"{m * 100:.2f} ± {s * 100:.2f}%" if pct else f"{m:.3f} ± {s:.3f}"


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
    return [0.5, 0.6, 0.7, 0.8, 0.85] if args.dataset == "cifar10" else [0.2, 0.3, 0.4, 0.5, 0.6]


# ============================================================================
# Thí nghiệm 1: dò learning rate cho baseline trên tập validation
# ============================================================================
def exp_lrsearch(D, args):
    print("\n##### LR SEARCH (baseline Inception, chọn theo tập validation) #####")
    vals = {}
    for lr in args.search_lrs:
        rs = [run_one(VAR["inception"], lr, args.search_epochs, s, D, args) for s in range(args.search_seeds)]
        vals[lr] = [r["val_top1"][-1] for r in rs]
    best = max(args.search_lrs, key=lambda lr: np.mean(vals[lr]))
    md = ["## Dò learning rate cho Inception (tập validation 5k, không dùng tập test)", "",
          "| lr | val accuracy cuối |", "|---|---|"]
    md += [f"| {lr:g} | {pm(vals[lr])} |" for lr in args.search_lrs]
    md += ["", f"=> chọn `base_lr = {best:g}` (các biến thể x5, x30 nhân hệ số lên mức này)"]
    emit(md, args)
    with open(os.path.join(args.out, "lrsearch.json"), "w", encoding="utf-8") as f:
        json.dump({"best": best, "val": {str(k): v for k, v in vals.items()}}, f)
    plt = get_plt()
    plt.figure(figsize=(5.5, 4))
    plt.semilogx(args.search_lrs, [np.mean(vals[l]) for l in args.search_lrs], "o-")
    plt.xlabel("learning rate (Inception, không BN)")
    plt.ylabel("Validation accuracy")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_lrsearch.png"), dpi=150)
    plt.close()
    return best


def resolve_base_lr(D, args):
    if args.base_lr is not None:
        return args.base_lr
    p = os.path.join(args.out, "lrsearch.json")
    if os.path.exists(p) and not args.force:
        with open(p, encoding="utf-8") as f:
            return json.load(f)["best"]
    return exp_lrsearch(D, args)


# ============================================================================
# Thí nghiệm 2: so sánh chính (Hình 1, 2, 3, 4 thu nhỏ)
# ============================================================================
def exp_main(D, args, base_lr):
    print(f"\n##### MAIN (base_lr = {base_lr:g}, {args.seeds} seed, {args.epochs} epoch) #####")
    runs = {}
    for name in args.variants:
        cfg = VAR[name]
        print(f"\n=== {name} (lr = {base_lr * cfg.lr_mult:g}, bn = {cfg.bn}, act = {cfg.act}) ===")
        runs[name] = [run_one(cfg, base_lr, args.epochs, s, D, args) for s in range(args.seeds)]
    report_main(runs, D, args, base_lr)
    return runs


def report_main(runs, D, args, base_lr):
    plt = get_plt()
    S = args.seeds
    steps = np.array(next(iter(runs.values()))[0]["steps"])
    ref = runs.get("inception")
    target = float(np.mean([max(r["test_top1"]) for r in ref])) if ref else None
    ms = milestones(args)

    # ---- Bảng 1: kiểu Hình 3 ----
    md = [f"## Kết quả chính ({args.dataset}, {S} seed, {args.epochs} epoch, base_lr = {base_lr:g})", ""]
    thead = f"Steps to {target:.1%}" if target else "Steps to target"
    md += ["### Bảng kiểu Hình 3 (mốc = độ chính xác tối đa trung bình của Inception)", "",
           f"| Model | lr | {thead} | Max acc | Final acc | Final top-5 | Phát tán |", "|---|---|---|---|---|---|---|"]
    for name, rs in runs.items():
        reach = [first_step(r["steps"], r["test_top1"], target) if target else None for r in rs]
        nd = sum(r["diverged"] for r in rs)
        stuck = sum((not r["diverged"]) and max(r["test_top1"]) < 1.0 / D["ncls"] + 0.03 for r in rs)
        md.append(f"| {name} | {base_lr * VAR[name].lr_mult:g} | {fmt_reach(reach)} | "
                  f"{pm([max(r['test_top1']) for r in rs])} | {pm([r['final_top1'] for r in rs])} | "
                  f"{pm([r['final_top5'] for r in rs])} | {nd}/{len(rs)} nổ, {stuck}/{len(rs)} kẹt ở mức đoán mò |")

    # ---- Bảng 2: nhiều mốc ----
    md += ["", "### Số bước để đạt các mốc độ chính xác (trung bình trên các seed đạt được; k/S = số seed đạt)", "",
           "| Model | " + " | ".join(f"{m:.0%}" for m in ms) + " |", "|---|" + "---|" * len(ms)]
    for name, rs in runs.items():
        cells = [fmt_reach([first_step(r["steps"], r["test_top1"], m) for r in rs]) for m in ms]
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    # ---- Bảng 3: ensemble + multicrop (kiểu Hình 4) ----
    yte = D["yte"].cpu().numpy()

    def acc_np(p):
        t1 = float((p.argmax(1) == yte).mean())
        k = min(5, p.shape[1])
        t5 = float((np.argsort(p, 1)[:, -k:] == yte[:, None]).any(1).mean())
        return t1, t5

    md += ["", "### Single / flip-TTA ('multicrop' thu nhỏ) / Ensemble (kiểu Hình 4), top-1 | top-5", "",
           "| Model | #net | Single | Single + flip | Ensemble | Ensemble + flip |", "|---|---|---|---|---|---|"]
    for name, rs in runs.items():
        good = [r for r in rs if not r["diverged"] and r["probs_path"]]
        if len(good) < 2:
            continue
        P = np.stack([np.load(r["probs_path"]).astype(np.float32) for r in good])      # n,2,N,C
        s = np.mean([acc_np(p[0]) for p in P], axis=0)
        st = np.mean([acc_np(p[1]) for p in P], axis=0)
        e, et = acc_np(P[:, 0].mean(0)), acc_np(P[:, 1].mean(0))
        f2 = lambda a: f"{a[0]:.2%} / {a[1]:.2%}"
        md.append(f"| {name} | {len(good)} | {f2(s)} | {f2(st)} | {f2(e)} | {f2(et)} |")

    # ---- Bảng 4: lệch train/eval của BN ----
    md += ["", "### BN: thống kê running-average (đang dùng khi eval) vs thống kê quần thể tính lại (Algorithm 2)", "",
           "| Model | Test acc cuối (running) | Test acc cuối (tính lại) | Chênh lệch |", "|---|---|---|---|"]
    for name, rs in runs.items():
        if not VAR[name].bn:
            continue
        good = [r for r in rs if not r["diverged"] and r["recal_top1"]]
        if not good:
            continue
        a = [r["final_top1"] for r in good]
        b = [r["recal_top1"][-1] for r in good]
        md.append(f"| {name} | {pm(a)} | {pm(b)} | {np.mean(b) - np.mean(a):+.2%} |")
    emit(md, args)

    # ---- Hình 2: trung bình ± std ----
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for k, zoom in enumerate((False, True)):
        for name, rs in runs.items():
            A = stack(rs, "test_top1")
            m, sd = A.mean(0), A.std(0)
            ln, = ax[k].plot(steps, m, line_style(name), label=name, lw=1.5)
            ax[k].fill_between(steps, m - sd, m + sd, color=ln.get_color(), alpha=0.15)
            if k == 0 and target and name != "inception":
                reach = [first_step(r["steps"], r["test_top1"], target) for r in rs]
                ok = [v for v in reach if v is not None]
                if ok:
                    ax[k].plot([np.mean(ok)], [target], "D", color="gray", ms=6)
        if target:
            ax[k].axhline(target, color="gray", lw=0.6, ls="--")
        ax[k].set_xlabel("Training steps")
        ax[k].set_ylabel("Test accuracy (top-1)")
        ax[k].grid(alpha=0.3)
        if zoom:
            ax[k].set_xlim(steps[-1] * 0.4, steps[-1])
            top = max(stack(rs, "test_top1").mean(0).max() for rs in runs.values())
            ax[k].set_ylim(max(top - 0.25, 0.0), top + 0.01)
            ax[k].set_title("Phóng to nửa sau")
        else:
            ax[k].set_title(f"Hình 2: trung bình ± std trên {S} seed ({args.dataset})")
            ax[k].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig2_mean_std.png"), dpi=150)
    plt.close()

    # ---- Chẩn đoán: loss, weight norm, grad norm ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for k, (key, title) in enumerate([("train_loss", "Train loss (trung bình theo khoảng)"),
                                      ("wnorm", "Chuẩn trọng số (conv + fc)"),
                                      ("gnorm", "Chuẩn gradient")]):
        for name, rs in runs.items():
            ax[k].plot(steps, nanmean(stack(rs, key)), line_style(name), label=name, lw=1.3)
        ax[k].set_yscale("log")
        ax[k].set_title(title)
        ax[k].set_xlabel("Training steps")
        ax[k].grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_diagnostics.png"), dpi=150)
    plt.close()

    # ---- Hình 1 thu nhỏ: phân vị đầu vào nonlinearity ----
    pairs = [n for n in ("inception", "bn_baseline") if n in runs]
    if pairs:
        fig, ax = plt.subplots(len(pairs), 2, figsize=(11, 3.6 * len(pairs)), squeeze=False)
        for i, name in enumerate(pairs):
            r = runs[name][0]
            for j, (key, lab) in enumerate([("pct_early", "lớp nông (conv thứ 2)"), ("pct_deep", "lớp sâu (Inception cuối)")]):
                P = np.array(r[key], dtype=float)
                for q, ls in zip(range(3), (":", "-", ":")):
                    ax[i, j].plot(r["steps"], P[:, q], "k" + ls)
                ax[i, j].set_title(f"{name}: {lab} (phân vị 15/50/85)")
                ax[i, j].set_xlabel("Training steps")
                ax[i, j].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "fig1_percentiles.png"), dpi=150)
        plt.close()
    print("Đã lưu: fig2_mean_std.png, fig_diagnostics.png, fig1_percentiles.png trong", args.out)


# ============================================================================
# Thí nghiệm 3: quét learning rate (Mục 3.3)
# ============================================================================
def exp_lrsweep(D, args):
    print("\n##### LR SWEEP #####")
    res = {}
    for name in ("inception", "bn_baseline"):
        res[name] = {}
        for lr in args.sweep_lrs:
            rs = [run_one(VAR[name], lr, args.sweep_epochs, s, D, args) for s in range(args.sweep_seeds)]
            res[name][lr] = [r["test_top1"][-1] for r in rs]
            print(f"  {name} lr={lr:g}: {pm(res[name][lr])}")
    md = [f"## Quét learning rate ({args.sweep_epochs} epoch, {args.sweep_seeds} seed; 'phát tán' = mức đoán mò)", "",
          "| lr | Inception (không BN) | BN-Baseline (có BN) |", "|---|---|---|"]
    for lr in args.sweep_lrs:
        md.append(f"| {lr:g} | {pm(res['inception'][lr])} | {pm(res['bn_baseline'][lr])} |")
    emit(md, args)
    plt = get_plt()
    plt.figure(figsize=(6.5, 4.5))
    for name, c in (("inception", "k"), ("bn_baseline", "r")):
        m = np.array([np.mean(res[name][l]) for l in args.sweep_lrs])
        s = np.array([np.std(res[name][l]) for l in args.sweep_lrs])
        plt.semilogx(args.sweep_lrs, m, "o-", color=c, label=name)
        plt.fill_between(args.sweep_lrs, m - s, m + s, color=c, alpha=0.15)
    plt.xlabel("learning rate")
    plt.ylabel("Test accuracy cuối")
    plt.title("BN chịu được dải learning rate rộng hơn (Mục 3.3)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_lrsweep.png"), dpi=150)
    plt.close()


# ============================================================================
# Thí nghiệm 4: ablation các sửa đổi ở Mục 4.2.1
# ============================================================================
def exp_ablation(D, args, base_lr):
    print(f"\n##### ABLATION (base_lr = {base_lr:g}) #####")
    names = ["bn_baseline"] + ABL_ADD + ["bn_x5"] + (ABL_LOO if args.loo else [])
    runs = {}
    for n in names:
        print(f"\n=== {n} ===")
        runs[n] = [run_one(VAR[n], base_lr, args.abl_epochs, s, D, args) for s in range(args.abl_seeds)]
    ms = milestones(args)
    mid = ms[len(ms) // 2]
    base_final = np.mean([r["final_top1"] for r in runs["bn_baseline"]])
    md = [f"## Ablation Mục 4.2.1 ({args.abl_epochs} epoch, {args.abl_seeds} seed)", "",
          f"| Cấu hình | Final acc | Max acc | Steps to {mid:.0%} | Δ so với bn_baseline |", "|---|---|---|---|---|"]
    for n in names:
        rs = runs[n]
        fin = [r["final_top1"] for r in rs]
        md.append(f"| {ABL_DESC[n]} | {pm(fin)} | {pm([max(r['test_top1']) for r in rs])} | "
                  f"{fmt_reach([first_step(r['steps'], r['test_top1'], mid) for r in rs])} | {np.mean(fin) - base_final:+.2%} |")
    emit(md, args)
    plt = get_plt()
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.5))
    m = [np.mean([r["final_top1"] for r in runs[n]]) for n in names]
    s = [np.std([r["final_top1"] for r in runs[n]]) for n in names]
    cols = ["gray" if n in ("bn_baseline", "bn_x5") else ("tab:blue" if n.startswith("abl") else "tab:orange") for n in names]
    ax.barh(range(len(names)), m, xerr=s, color=cols)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([ABL_DESC[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(max(0, min(m) - 0.05), max(m) + 0.02)
    ax.set_xlabel("Final test accuracy")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "fig_ablation.png"), dpi=150)
    plt.close()


# ============================================================================
def main():
    import sys
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8")   # tránh lỗi mã hóa tiếng Việt trên Windows
        except Exception:
            pass
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", default=["all"], choices=["all", "lrsearch", "main", "lrsweep", "ablation"])
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--width", type=float, default=1.0, help="hệ số nhân số kênh của mạng")
    p.add_argument("--init", default="kaiming", choices=["kaiming", "default"],
                   help="kaiming: He/Glorot cho mọi biến thể (công bằng); default: khởi tạo mặc định của PyTorch")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--base_lr", type=float, default=None, help="bỏ trống = tự dò bằng lrsearch")
    p.add_argument("--final_lr_ratio", type=float, default=0.5,
                   help="lr của Inception giảm còn bấy nhiêu lần ở cuối; BN x5/x30 giảm nhanh gấp 6 lần (số mũ)")
    p.add_argument("--fast_decay", type=float, default=6.0,
                   help="BN x5/x30 giảm lr nhanh gấp bấy nhiêu lần (số mũ của final_lr_ratio). Bài báo: 6; "
                        "khi final_lr_ratio nhỏ (vd 0.05) nên dùng 2 để lr không về ~0")
    p.add_argument("--eval_every", type=int, default=150)
    p.add_argument("--recal_every", type=int, default=5, help="tính lại thống kê BN sau mỗi bấy nhiêu lần eval")
    p.add_argument("--variants", nargs="+", default=MAIN_VARIANTS, choices=MAIN_VARIANTS)
    p.add_argument("--milestones", nargs="+", type=float, default=None)
    p.add_argument("--search_lrs", nargs="+", type=float, default=[0.01, 0.03, 0.1, 0.3])
    p.add_argument("--search_epochs", type=int, default=10)
    p.add_argument("--search_seeds", type=int, default=1)
    p.add_argument("--sweep_lrs", nargs="+", type=float, default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    p.add_argument("--sweep_epochs", type=int, default=10)
    p.add_argument("--sweep_seeds", type=int, default=1)
    p.add_argument("--abl_epochs", type=int, default=20)
    p.add_argument("--abl_seeds", type=int, default=2)
    p.add_argument("--loo", action="store_true", help="thêm ablation gỡ từng sửa đổi khỏi bn_x5")
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./bn_results_full")
    p.add_argument("--force", action="store_true", help="bỏ qua cache, chạy lại")
    p.add_argument("--quick", action="store_true", help="cấu hình rất nhỏ để kiểm tra nhanh toàn bộ pipeline")
    args = p.parse_args()

    for c in VAR.values():
        if c.decay_mult == 6.0:
            c.decay_mult = args.fast_decay

    if args.quick:
        args.epochs, args.seeds = 3, 2
        args.search_epochs, args.search_lrs = 2, [0.01, 0.03]
        args.sweep_epochs, args.sweep_lrs = 2, [0.01, 0.1, 1.0]
        args.abl_epochs, args.abl_seeds = 2, 1
        args.out = args.out.rstrip("/") + "_quick"

    exps = {"lrsearch", "main", "lrsweep", "ablation"} if "all" in args.exp else set(args.exp)
    os.makedirs(args.out, exist_ok=True)
    print("Device:", device, "| dataset:", args.dataset, "| out:", args.out)
    D = load_data(args)

    base_lr = None
    if exps & {"lrsearch", "main", "ablation"}:
        base_lr = exp_lrsearch(D, args) if ("lrsearch" in exps and args.base_lr is None) else resolve_base_lr(D, args)
        print(f"\n>>> base_lr = {base_lr:g}")
    if "main" in exps:
        exp_main(D, args, base_lr)
    if "lrsweep" in exps:
        exp_lrsweep(D, args)
    if "ablation" in exps:
        exp_ablation(D, args, base_lr)
    print("\nXong. Xem", os.path.join(args.out, "summary.md"), "và các file fig_*.png")


if __name__ == "__main__":
    main()