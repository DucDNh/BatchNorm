"""MNIST CPU. Cài bằng python -m pip install torch torchvision numpy matplotlib
python mnist_minibatch_vi.py            # 50.000 bước mini, đo cặp mỗi 5.000 bước
python mnist_minibatch_vi.py --both     # 2 mạng độc lập, toàn tập mỗi bước, rất lâu
python mnist_minibatch_vi.py --draw     # chỉ vẽ ở thời điểm khởi tạo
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


def pixels(x, order, out):
    # Chỉ đo trên ảnh đầu vào một lần vì pixel không đổi khi học.
    v, m = stats(x)
    batch = x[order[:BATCH]]
    times = [[stat_ms(batch, 30), stat_ms(x, 1)] for _ in range(3)]
    errors = []
    for ids in order.split(BATCH * 50):
        vb, mb = torch.var_mean(x[ids].view(-1, BATCH, 784), dim=1, correction=0)
        errors.extend(torch.stack([(mb-m).abs().mean(1), (vb-v).abs().mean(1)],1).tolist())
    save(out/"pixels.csv", ["mini_ms","full_ms","mean_MAE","variance_MAE"],
         [[*np.median(times,axis=0), *np.mean(errors,axis=0)]])


def report(out, rows, pairs):
    save(out/"statistics.csv", ["step","layer","mini_ms","full_ms","mean_MAE",
        "variance_MAE","full_mean_unit0","mini_mean_unit0","full_var_unit0","mini_var_unit0"], rows)
    save(out/"paired_steps.csv", ["step","mini_ms","full_ms"], pairs)
    charts(out)


def charts(out):
    a = np.loadtxt(out/"statistics.csv",delimiter=",",skiprows=1,ndmin=2)
    pairs = np.loadtxt(out/"paired_steps.csv",delimiter=",",skiprows=1,ndmin=2)
    pix = np.loadtxt(out/"pixels.csv",delimiter=",",skiprows=1)
    results = []
    fig, axes = plt.subplots(1,3,figsize=(15,4.6),layout="constrained")
    titles = ["Thời gian tính trung bình và phương sai\ncủa các pixel đầu vào (ms)",
              "Thời gian tính trung bình và phương sai\ncủa một lớp ẩn (ms)",
              "Thời gian cho một bước\nhuấn luyện (ms)"]
    for ax,title,key,values in zip(axes,titles,["pixels","hidden","sgd"],
            [pix[:2],np.median(a[:,2:4],axis=0),np.median(pairs[:,1:],axis=0)]):
        ratio = values[1]/values[0]
        results.append([key,*values,ratio])
        print(title.replace("\n"," "),values, "Toàn tập / Mini-batch =",round(ratio,2))
        bars = ax.bar([0,1],values,width=.32,color=["#187b80","#d56132"],
                      edgecolor="black",linewidth=1.4)
        ax.set_xticks([0,1],["Mini-batch\n(60 ảnh)","Toàn bộ tập huấn luyện\n(60.000 ảnh)"])
        ax.set_xlim(-.5,1.5)
        ax.set_yscale("log")
        ax.set_ylim(values.min()/4,values.max()*4)
        ax.set_title(title,pad=12,fontfamily="DejaVu Serif")
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.bar_label(bars,fmt="%.4g",padding=4)
    axes[0].set_ylabel("Thời gian trung vị (ms, thang logarit)")
    fig.savefig(out/"cost.png",dpi=180)
    plt.close(fig)
    save(out/"summary.csv",["metric","mini_ms","full_ms","full_over_mini"],results)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for ax,col,title in zip(axes,[4,5],["Sai số ước lượng trung bình","Sai số ước lượng phương sai"]):
        for layer in (1,2,3):
            s=a[a[:,1]==layer]
            ax.plot(s[:,0],s[:,col],"o-",label=f"Lớp ẩn {layer}",markersize=4)
        ax.set(title=title,xlabel="Số bước huấn luyện",ylabel="Sai số tuyệt đối trung bình")
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(alpha=.2)
    fig.savefig(out/"errors.png",dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--both", action="store_true", help="Also train a separate full-statistics network")
    p.add_argument("--draw", action="store_true")
    p.add_argument("--replot",type=Path,help="Vẽ lại biểu đồ từ thư mục kết quả")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.replot:
        charts(args.replot)
        return
    if min(args.threads, args.steps, args.eval_every) < 1:
        p.error("Use positive integers")
    torch.set_num_threads(args.threads)
    out = args.out or Path("preview" if args.draw else ("stats_both" if args.both else "stats_paired"))
    if out.exists():
        from datetime import datetime
        out = out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    x, y = load(True)
    xt, yt = load(False) if not args.draw else (None,None)
    net = model()
    nets = [net, deepcopy(net)] if args.both else [net]
    opts = [torch.optim.SGD(n.parameters(), lr=LR) for n in nets]
    rng = torch.Generator().manual_seed(SEED)
    probe = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED+1))
    if args.draw:
        illustration(net,x,y,probe[:60],out)
        return
    pixels(x,probe,out)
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
    illustration(net,x,y,probe[:60],out)
    print("Output:", out.resolve())


@torch.no_grad()
def illustration(net,x,y,idx,out):
    """Hình không chữ. Lưới chỉ đại diện cho dữ liệu. Mật độ dùng đúng 60.000 và 60 activation."""
    from matplotlib.patches import Rectangle, FancyArrowPatch

    full, mini, ink = '#007D78','#DA3A37','#1E3653'
    # Cố định trọng số và chọn neuron thứ nhất trong lớp ẩn thứ nhất.
    z = net[0](x).numpy()
    b = z[idx.numpy()]
    save(out/"neuron.csv", ["source","count","mean","variance"],
         [[name,len(a),a[:,0].mean(),a[:,0].var()] for name,a in [('Full',z),('Mini',b)]])
    fig=plt.figure(figsize=(16,8),facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(800,0))
    ax.axis('off')
    def arrow(x0,y0,x1,y1,c):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=23,
                     lw=3,color=c,shrinkA=0,shrinkB=0))
    def grid(ids,nrows,ncols,left,top,width,color):
        arr=x[ids].numpy().reshape(-1,28,28)
        a=np.pad(arr,((0,0),(2,2),(2,2)),constant_values=1)
        a=a.reshape(nrows,ncols,32,32).transpose(0,2,1,3).reshape(nrows*32,ncols*32)
        height=width*nrows/ncols
        ax.add_patch(Rectangle((left-5,top-5),width+10,height+10,fc="white",ec="none",zorder=2))
        ax.imshow(a,zorder=2,extent=[left,left+width,top+height,top],aspect='auto',interpolation='nearest',cmap='gray')
        ax.add_patch(Rectangle((left-5,top-5),width+10,height+10,fill=False,ec=color,lw=3,zorder=2))
    # Lưới 200 ảnh giống mẫu, chỉ phục vụ minh họa.
    ids=torch.cat([torch.where(y==k)[0][:20] for k in range(10)])
    for d in (24,12):
        ax.add_patch(Rectangle((29+d,265-d),550,280,ec='#97AABE',fc='white',lw=1.5,zorder=-1))
    grid(ids,10,20,34,270,540,ink)
    for cy,c in [(205,full),(595,mini)]:
        ax.plot([618,642,642],[400,400,cy],lw=2.8,c=c)
        arrow(642,cy,709,cy,c)
        arrow(1098,cy,1160,cy,c)
    # Đại diện cho 60.000 ảnh bằng nhiều trang thu nhỏ, mỗi trang có 432 ảnh.
    for page in range(3):
        grid(torch.arange(page*432,(page+1)*432),18,24,758-12*page,55+12*page,322,full)
    grid(idx,6,10,732,491,346,mini)
    # Ước lượng mật độ từ histogram làm trơn, cùng thang đo cho hai nhánh.
    values=z[:,0]
    h=values.std()*.24
    edges=np.linspace(values.min()-3*h,values.max()+3*h,401)
    xx=(edges[:-1]+edges[1:])/2
    kernel=np.exp(-.5*((xx[:,None]-xx[None,:])/h)**2)/(np.sqrt(2*np.pi)*h)
    def density(a):
        return kernel @ np.histogram(a,bins=edges)[0]/len(a)
    f,g=density(values),density(b[:,0])
    xs=1177+(xx-xx.min())/np.ptp(xx)*386
    def pos(t):
        return np.interp(t,xx,xs)
    scale=235/max(f.max(),g.max())
    for cy,c,a,d in [(205,full,values,f),(595,mini,b[:,0],g)]:
        base=cy+116
        mid=a.mean()
        sd=a.std()
        ax.fill_between(xs,base,base-d*scale,color=c,alpha=.13)
        if c==mini:
            ax.plot(xs,base-f*scale,color=full,lw=2.1,ls='--',alpha=.8)
        ax.plot(xs,base-d*scale,color=c,lw=3.3)
        ax.plot([pos(mid),pos(mid)],[base,base-255],ls=':',lw=2.3,c=c)
        arrow(1172,base,1576,base,ink)
        ax.plot([pos(mid-sd),pos(mid+sd)],[base+24]*2,'|-',ms=13,mew=2.2,lw=2.2,color=c)
        ax.scatter(pos(mid),base+24,s=52,color=c)
    fig.savefig(out/"mnist_full_mini.png",dpi=180)
    plt.close(fig)

if __name__ == "__main__":
    main()
