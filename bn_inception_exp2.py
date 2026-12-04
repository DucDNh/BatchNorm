"""Experiment 2 (Ioffe & Szegedy, §4.2), single-device PyTorch adaptation.
Examples:
  python bn_inception_exp2.py  # CIFAR-10, 5 models, 15 epochs, seed 0
  python bn_inception_exp2.py --dataset imagenet --data /datasets/imagenet --base-lr 0.0015
ImageNet expects train/<class> and val/<class>, both with the same 1000 classes.
Outputs: per-seed JSON (completed runs are reused), validation plots, summary.csv.
"""
import argparse
import copy
import csv
import hashlib
import json
import time
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T
from dataclasses import dataclass


@dataclass(frozen=True)
class Cfg:
    bn: bool = False
    mult: int = 1
    act: str = "relu"
    dropout: float = 0.4
    wd: float = 5e-4
    lrn: bool = True
    decay_mult: int = 1
    jitter: float = 0.4


def modified(mult, act="relu"):
    return Cfg(True, mult, act, 0., 1e-4, False, 6, 0.1)


VAR = {"inception": Cfg(), "bn_baseline": Cfg(bn=True),
       "bn_x5": modified(5), "bn_x15": modified(15), "bn_x30": modified(30),
       "bn_x5_sigmoid": modified(5, "sigmoid"),
       "inception_sigmoid": Cfg(act="sigmoid"), "inception_x5": Cfg(mult=5)}
DEFAULT = ["inception", "bn_baseline", "bn_x5", "bn_x15", "bn_x30"]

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
    def __init__(self, cfg, num_classes=10, width=1.0, init="kaiming", large_images=False):
        super().__init__()
        c = lambda n: max(8, int(round(n * width / 2)) * 2)
        c1, c2 = ConvBlock(3, c(32), 3, cfg), ConvBlock(c(32), c(64), 3, cfg)
        if large_images:
            c1.conv = nn.Conv2d(3, c(32), 7, stride=2, padding=3, bias=not cfg.bn)
            stem = [c1, nn.MaxPool2d(3, 2, 1), c2]
        else:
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
        self.probe_blocks = (c2, i4.p3[1])
        self.fc = nn.Linear(i4.cout, num_classes)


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
def data_for(args, jitter):
    if args.dataset == "imagenet":
        norm = T.Normalize((.485, .456, .406), (.229, .224, .225))
        train_tf = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(),
                              T.ColorJitter(brightness=jitter, contrast=jitter), T.ToTensor(), norm])
        val_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])
        train = datasets.ImageFolder(Path(args.data) / "train", train_tf)
        val = datasets.ImageFolder(Path(args.data) / "val", val_tf)
        if len(train.classes) != 1000 or train.class_to_idx != val.class_to_idx:
            raise ValueError("ImageNet requires matching folders for all 1000 classes in train and val.")
        return train, val, 1000
    is10 = args.dataset == "cifar10"
    ds = datasets.CIFAR10 if is10 else datasets.CIFAR100
    norm = (T.Normalize((.4914,.4822,.4465), (.2470,.2435,.2616)) if is10 else
            T.Normalize((.5071,.4865,.4409), (.2673,.2564,.2762)))
    train_tf = T.Compose([T.RandomCrop(32, padding=4, padding_mode="reflect"),
                          T.RandomHorizontalFlip(), T.ColorJitter(brightness=jitter, contrast=jitter),
                          T.ToTensor(), norm])
    train = ds(args.data, train=True, download=True, transform=train_tf)
    val = ds(args.data, train=True, transform=T.Compose([T.ToTensor(), norm]))
    indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(1234)).tolist()
    return Subset(train, indices[5000:]), Subset(val, indices[:5000]), 10 if is10 else 100


def topk_counts(scores, labels):
    indices = scores.topk(min(5, scores.shape[1]), dim=1).indices
    return torch.stack([(scores.argmax(1) == labels).sum(),
                        (indices == labels[:, None]).any(1).sum()])


@torch.inference_mode()
def evaluate(net, loader, device, probes=False):
    net.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    quantiles = {}
    def hook_for(key):
        def hook(module, inputs, output):
            channel = output[:32, 0].flatten()
            channel = channel[::max(1, channel.numel() // 32000)]
            quantiles[key] = torch.quantile(channel, channel.new_tensor([.15,.5,.85])).tolist()
        return hook
    for i, (images, labels) in enumerate(loader):
        handles = []
        if probes and i == 0:
            handles = [block.bn.register_forward_hook(hook_for(key))
                       for key, block in zip(("early","deep"), net.probe_blocks)]
        try:
            logits = net(images.to(device, non_blocking=True))
        finally:
            for h in handles:
                h.remove()
        if not torch.isfinite(logits).all():
            return None
        labels = labels.to(device, non_blocking=True)
        totals[:2] += topk_counts(logits, labels)
        totals[2] += nn.functional.cross_entropy(logits, labels, reduction="sum")
    top1, top5, loss = (totals / len(loader.dataset)).tolist()
    return dict(val_top1=top1, val_top5=top5, val_loss=loss, **quantiles)


@torch.inference_mode()
def final_cifar(net, args, train, val, device, path, cfg):
    dataset = type(val.dataset)
    clean = val.dataset.transform
    test = dataset(args.data, train=False, transform=clean)
    loader = DataLoader(test, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    net.eval()
    singles, flips = [], []
    for images, _ in loader:
        images = images.to(device)
        prob = net(images).softmax(1)
        flipped = net(images.flip(-1)).softmax(1)
        singles.append(prob.cpu())
        flips.append(((prob + flipped) / 2).cpu())
    single, tta = torch.cat(singles), torch.cat(flips)
    labels = torch.tensor(test.targets)
    scores = {}
    for tag, probs in [("test",single), ("test_flip",tta)]:
        if not torch.isfinite(probs).all():
            raise ValueError("Nonfinite final CIFAR test predictions")
        scores[tag+"_top1"], scores[tag+"_top5"] = (topk_counts(probs, labels).double()/len(labels)).tolist()
    np.savez(path, single=single.numpy(), flip=tta.numpy(), labels=labels.numpy())
    scores["prob_file"] = path.name
    if cfg.bn:
        # Fixed, unaugmented training images. Change only BN buffers on a copy.
        calibrated = copy.deepcopy(net).eval()
        for mod in calibrated.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.reset_running_stats()
                mod.momentum = None
                mod.train()
        ids = train.indices[:min(len(train), 16 * args.batch)]
        calibration = Subset(val.dataset, ids)
        for images, _ in DataLoader(calibration, batch_size=args.batch):
            calibrated(images.to(device))
        result = evaluate(calibrated, loader, device)
        scores["test_recal_top1"] = result["val_top1"] if result else None
    return scores


def run(args, name, seed, device, train, val, classes):
    cfg = VAR[name]
    settings = dict(dataset=args.dataset, data=str(Path(args.data).resolve()), model=name,
                    seed=seed, epochs=args.epochs, base_lr=args.base_lr, batch=args.batch,
                    final_ratio=args.final_ratio, width=args.width, workers=args.workers,
                    extended=args.extended, eval_every=args.eval_every, device=str(device), torch_version=str(torch.__version__),
                    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    path = args.out / f"{name}_seed{seed}_{digest}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        probs = cached.get("prob_file")
        if not probs or (path.parent / probs).is_file():
            return cached
    torch.manual_seed(seed)
    def loader(ds, training):
        generator = torch.Generator().manual_seed(seed + int(training))
        return DataLoader(ds, batch_size=args.batch, shuffle=training, drop_last=training,
                          num_workers=args.workers, generator=generator, pin_memory=device.type=="cuda",
                          persistent_workers=args.workers > 0)
    batches, validation = loader(train, True), loader(val, False)
    net = MiniInception(cfg, classes, args.width, large_images=args.dataset=="imagenet").to(device)
    initial = args.base_lr * cfg.mult
    opt = torch.optim.SGD(net.parameters(), lr=initial, momentum=.9, weight_decay=cfg.wd)
    total = args.epochs * len(batches)
    if not total:
        raise ValueError("No training batches. Reduce --batch.")
    interval = args.eval_every or len(batches)
    rec = dict(settings=settings, initial_lr=initial, steps=[], val=[], failed_at=None, reason=None)
    step = 0

    rec["history"] = []
    start = time.perf_counter()
    accum = torch.zeros(2, dtype=torch.float64, device=device)
    examples = 0

    def measure():
        nonlocal examples
        metrics = evaluate(net, validation, device, probes=name in ("inception","bn_baseline"))
        if metrics is None:
            rec.update(failed_at=step, reason="nonfinite validation logits")
        else:
            rec["steps"].append(step)
            acc = metrics["val_top1"]
            rec["val"].append(acc)
            train_loss, train_acc = (accum/examples).tolist() if examples else (None, None)
            weights = [p.detach().norm() for p in net.parameters() if p.ndim > 1]
            grads = [p.grad.detach().norm() for p in net.parameters() if p.grad is not None]
            row = dict(step=step, lr=opt.param_groups[0]["lr"], train_loss=train_loss,
                       train_top1=train_acc, weight_norm=torch.stack(weights).norm().item(),
                       grad_norm=torch.stack(grads).norm().item() if grads else None,
                       elapsed_s=time.perf_counter()-start, **metrics)
            rec["history"].append(row)
            print(f"lr={row['lr']:.5g} val_loss={metrics['val_loss']:.4f} top5={metrics['val_top5']:.2%}", end=" | ")
            accum.zero_()
            examples = 0
            print(f"{name} seed={seed} step={step}/{total} val={acc:.2%}", flush=True)
        net.train()

    measure()
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        if rec["failed_at"] is not None:
            break
        for images, labels in batches:
            lr = initial * args.final_ratio ** (cfg.decay_mult * step / max(1, total-1))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            labels = labels.to(device, non_blocking=True)
            logits = net(images.to(device, non_blocking=True))
            loss = nn.functional.cross_entropy(logits, labels)
            step += 1
            if not torch.isfinite(loss):
                rec.update(failed_at=step, reason="nonfinite train loss")
                break
            accum[0] += loss.detach() * len(labels)
            accum[1] += (logits.detach().argmax(1) == labels).sum()
            examples += len(labels)
            loss.backward()
            opt.step()
            if step % interval == 0 or step == total:
                measure()
                if rec["failed_at"] is not None:
                    break
        if rec["failed_at"] is None:
            seconds = (time.perf_counter() - train_start) / epoch
            remaining = seconds * (args.epochs - epoch) / 60
            print(f"{name} seed={seed} | epoch {epoch}/{args.epochs} | {seconds:.1f} s/epoch"
                  f" | about {remaining:.1f} min left for this run", flush=True)
    if args.extended and args.dataset != "imagenet" and rec["failed_at"] is None:
        rec.update(final_cifar(net, args, train, val, device, path.with_suffix(".npz"), cfg))
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, allow_nan=False, indent=2))
    tmp.replace(path)
    return rec


def detailed_report(runs, out, plt):
    lines = ["# Experiment 2", "", "Validation accuracy. Mean ± population SD across completed seeds; one seed shows only its value.", "",
             "| Model | Completed | Best top-1 | Final top-1 | Final top-5 | Final loss |",
             "|---|---:|---:|---:|---:|---:|"]
    def stat(values, fmt=".2%"):
        if not values:
            return "—"
        value = format(np.mean(values), fmt)
        if len(values) > 1:
            value += " ± " + format(np.std(values), fmt)
        return value
    history = []
    for name, rs in runs.items():
        good = [r for r in rs if r["failed_at"] is None]
        cells = [stat([max(r["val"]) for r in good])]
        for key in ("val_top1", "val_top5", "val_loss"):
            cells.append(stat([r["history"][-1][key] for r in good], ".4f" if key=="val_loss" else ".2%"))
        lines.append(f"| {name} | {len(good)}/{len(rs)} | " + " | ".join(cells) + " |")
        for r in rs:
            for row in r["history"]:
                flat = dict(model=name, seed=r["settings"]["seed"], **row)
                for layer in ("early", "deep"):
                    for q, value in zip((15,50,85),flat.pop(layer, [])):
                        flat[f"{layer}_p{q}"] = value
                history.append(flat)
    if history:
        with (out/"history.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in history for k in row)))
            w.writeheader()
            w.writerows(history)
    levels = (.5,.6,.7,.8,.85)
    lines.extend(["", "First observed validation step, averaged over reaching seeds (reached/attempted).", "",
                  "| Model | " + " | ".join(f"{v:.0%}" for v in levels) + " |", "|---|"+"---:|"*len(levels)])
    for name, rs in runs.items():
        cells = []
        for v in levels:
            steps = [next((s for s,a in zip(r["steps"],r["val"]) if a>=v), None) for r in rs]
            reached = [s for s in steps if s is not None]
            cells.append((f"{np.mean(reached):,.0f}" if reached else "—") + f" ({len(reached)}/{len(rs)})")
        lines.append("| "+name+" | "+" | ".join(cells)+" |")
    fig, axes = plt.subplots(2,2,figsize=(11,7))
    for ax,key in zip(axes.flat, ("train_loss","val_loss","weight_norm","grad_norm")):
        for name,rs in runs.items():
            for idx,r in enumerate(rs):
                h = r["history"]
                ax.plot([x["step"] for x in h],[x[key] for x in h],color=f"C{list(runs).index(name)}",
                        label=name if idx==0 else None, alpha=.8)
        ax.set(xlabel="Optimizer steps",ylabel=key)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"diagnostics.png",dpi=150)
    plt.close(fig)
    probes = [(name,rs[0]) for name,rs in runs.items() if any("early" in x for x in rs[0]["history"])]
    if probes:
        fig, axes = plt.subplots(len(probes),2,figsize=(10,3*len(probes)),squeeze=False)
        for row,(name,r) in enumerate(probes):
            for ax,layer in zip(axes[row],("early","deep")):
                for col,q in enumerate((15,50,85)):
                    ax.plot(r["steps"],[h[layer][col] for h in r["history"]],label=f"P{q}")
                ax.set(title=f"{name} – {layer}, seed {r['settings']['seed']}",xlabel="Optimizer steps")
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/"percentiles.png",dpi=150)
        plt.close(fig)
    extended = [(name,[r for r in rs if r.get("prob_file")]) for name,rs in runs.items()]
    if any(rs for _,rs in extended):
        lines.extend(["","Final CIFAR test accuracy. Single values are averaged over completed seeds.", "",
                      "| Model | Nets | Single top-1 / top-5 | Flip top-1 / top-5 | Ensemble top-1 / top-5 | Ensemble + flip | BN recal top-1 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for name,rs in extended:
            if not rs:
                continue
            cells = [" / ".join(stat([r[tag+k] for r in rs]) for k in ("_top1","_top5")) for tag in ("test","test_flip")]
            for key in ("single","flip"):
                if len(rs)<2:
                    cells.append("—")
                    continue
                total = None
                for r in rs:
                    with np.load(out/r["prob_file"]) as z:
                        if total is None:
                            total = z[key].astype(np.float64)
                            labels = z["labels"]
                        else:
                            total += z[key]
                idx = np.argsort(-total,axis=1,kind="stable")[:,:5]
                cells.append(f"{(idx[:,0]==labels).mean():.2%} / {(idx==labels[:,None]).any(1).mean():.2%}")
            cells.append(stat([r["test_recal_top1"] for r in rs if r.get("test_recal_top1") is not None]))
            lines.append(f"| {name} | {len(rs)} | "+" | ".join(cells)+" |")
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def report(runs, out, fixed_target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    detailed_report(runs, out, plt)
    # Pair each seed with the peak of its own Inception run, unless a fixed target is requested.
    refs = {r["settings"]["seed"]: max(r["val"]) for r in runs.get("inception", [])
            if r["failed_at"] is None}
    rows = []
    for name, records in runs.items():
        for r in records:
            seed = r["settings"]["seed"]
            target = fixed_target if fixed_target is not None else refs.get(seed)
            reach = next((s for s,a in zip(r["steps"], r["val"]) if target is not None and a >= target), None)
            rows.append(dict(model=name, seed=seed, initial_lr=r["initial_lr"], target=target,
                             first_step=reach, max_observed_val=max(r["val"], default=None),
                             final_val=r["val"][-1] if r["failed_at"] is None else None,
                             failed_at=r["failed_at"], reason=r["reason"]))
    with (out/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename, names in [("validation", list(runs)), ("bn_lr", ["bn_x5","bn_x15","bn_x30"])]:
        names = [n for n in names if n in runs]
        if not names:
            continue
        fig, ax = plt.subplots(figsize=(10,5))
        for i,name in enumerate(names):
            rs = runs[name]
            color = f"C{i}"
            for r in rs:
                ax.plot(r["steps"], r["val"], color=color, alpha=.23, lw=.9)
                if r["failed_at"] is not None:
                    ax.plot(r["failed_at"], .015, marker="x", color=color, transform=ax.get_xaxis_transform())
            # Only report the mean through the last checkpoint observed for EVERY seed.
            n = min(len(r["val"]) for r in rs)
            mean = np.mean([r["val"][:n] for r in rs], axis=0) if n else []
            if n and len(rs)>1:
                sd = np.std([r["val"][:n] for r in rs], axis=0)
                ax.fill_between(rs[0]["steps"][:n], mean-sd, mean+sd, color=color, alpha=.12)
            completed = sum(r["failed_at"] is None for r in rs)
            ax.plot(rs[0]["steps"][:n], mean, color=color, lw=2,
                    label=f"{name} (LR {rs[0]['initial_lr']:g}, completed {completed}/{len(rs)})")
        if fixed_target is not None:
            ax.axhline(fixed_target, lw=1, ls=":", color="gray")
        ax.set(xlabel="Optimizer steps", ylabel="Single-crop validation top-1",
               title="Thin lines: seeds   |   Bold: mean across all seeds   |   ×: divergence")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/f"{filename}.png", dpi=160)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["cifar10","cifar100","imagenet"], default="cifar10")
    p.add_argument("--data", default="./data")
    p.add_argument("--out", type=Path, default=Path("./results_exp2"))
    p.add_argument("--variants", nargs="+", choices=list(VAR), default=DEFAULT)
    p.add_argument("--base-lr", type=float, default=.0015, help="Paper LR. Use 0.1 for the previous CIFAR scale.")
    p.add_argument("--batch", type=int, help="Default: 128 for CIFAR, 32 for ImageNet")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=0, help="Validation interval in steps; 0 = once per epoch.")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--width", type=float, default=1.)
    p.add_argument("--final-ratio", type=float, default=.5, help="Baseline final/initial LR; modified BN uses its sixth power.")
    p.add_argument("--target", type=float, help="Fixed validation fraction; default = peak Inception for the same seed.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="On Windows, auto requires CUDA to avoid an accidental slow CPU run.")
    p.add_argument("--extended", action="store_true", help="CIFAR final test, flip TTA, BN recalibration and multi-seed ensemble")
    args = p.parse_args()
    if args.extended and args.dataset == "imagenet":
        p.error("--extended uses the labeled CIFAR test set; ImageNet supports validation diagnostics")
    if args.batch is None:
        args.batch = 32 if args.dataset == "imagenet" else 128
    if min(args.epochs,args.batch,args.seeds,args.width,args.base_lr)<=0 or args.workers<0 or args.eval_every<0:
        p.error("epochs, batch, seeds, width and base-lr must be positive; workers and eval-every must be nonnegative")
    if not 0 < args.final_ratio <= 1 or (args.target is not None and not 0 < args.target <= 1):
        p.error("final-ratio and target must be in (0, 1]")
    use_cuda = torch.cuda.is_available()
    if not use_cuda and (args.device == "cuda" or (os.name == "nt" and args.device == "auto")):
        p.error("CUDA unavailable. Check the Visual Studio Python environment and CUDA-enabled PyTorch. Use --device cpu for an explicit CPU run.")
    device = torch.device(args.device if args.device != "auto" else
                          "cuda" if use_cuda else "mps" if torch.backends.mps.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"Device: {device_name} | {len(set(args.variants))} models x {args.seeds} seeds"
          f" x {args.epochs} epochs | batch {args.batch}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name in dict.fromkeys(args.variants):
        train, val, classes = data_for(args, VAR[name].jitter)
        runs[name] = []
        for seed in range(args.seeds):
            runs[name].append(run(args, name, seed, device, train, val, classes))
            report(runs, args.out, args.target)
    print(f"Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
