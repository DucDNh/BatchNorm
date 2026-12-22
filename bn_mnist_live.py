"""python -m pip install torch torchvision matplotlib numpy
python bn_mnist_live.py                 # tải MNIST và tự huấn luyện
python bn_mnist_live.py --weights mnist_50000.pt   # dùng trọng số có sẵn
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision.datasets import MNIST

p=argparse.ArgumentParser()
p.add_argument('--weights',type=Path)
p.add_argument('--steps',type=int,default=50000)
p.add_argument('--unit',type=int,default=39,choices=range(1,101),metavar='1-100')
p.add_argument('--out',type=Path,default=Path('bn_images'))
args=p.parse_args()
out=args.out
out.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(1)
torch.manual_seed(0)
ds=MNIST('./data',train=True,download=True)
X=(ds.data>127).flatten(1).float()
labels=ds.targets
layers=[]
for d in [784,100,100]:
    layers.extend([nn.Linear(d,100,bias=False),nn.BatchNorm1d(100,eps=1e-4,track_running_stats=False),nn.Sigmoid()])
net=nn.Sequential(*layers,nn.Linear(100,10))
for mod in net:
    if isinstance(mod,nn.Linear):
        nn.init.normal_(mod.weight,std=.1)
        if mod.bias is not None: nn.init.zeros_(mod.bias)
net.train()
if args.weights:
    net.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
else:
    opt=torch.optim.SGD(net.parameters(),lr=.1)
    gen=torch.Generator().manual_seed(0)
    for step in range(args.steps):
        if step%1000==0: perm=torch.randperm(len(ds),generator=gen).reshape(-1,60)
        ids=perm[step%1000]
        loss=nn.functional.cross_entropy(net(X[ids]),labels[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step+1)%5000==0: print(step+1,loss.item(),flush=True)
    torch.save(net.state_dict(),out/f'mnist_{args.steps}.pt')

# Chọn một mini-batch cố định cho cả 4 hình, lấy activation thật trong forward.
idx=torch.randperm(len(ds),generator=torch.Generator().manual_seed(1))[:60]
batch=X[idx]
cache={}
def record(module,inputs,output):
    cache['before']=inputs[0].clone()
    cache['after']=output.clone()
hook=net[1].register_forward_hook(record)
with torch.no_grad():
    net(batch)
hook.remove()
j=args.unit-1
x=cache['before'][:,j].double()
mu=x.mean()                                  # 1
dev=x-mu
sq=dev.square()
var=sq.mean()                                # 2
den=(var+net[1].eps).sqrt()
z=dev/den                                    # 3
gamma,beta=net[1].weight[j].item(),net[1].bias[j].item()
y=gamma*z+beta                               # 4
ref=cache['after'][:,j].double()
torch.testing.assert_close(y,ref,atol=1e-5,rtol=1e-5)
print('Maximum error:',(y-ref).abs().max().item())
np.savetxt(out/'values.csv',np.column_stack([idx,labels[idx],x,dev,sq,z,y,ref]),delimiter=',',
           header='mnist_index,label,x,x_minus_mean,squared_deviation,x_hat,y,torch_bn',comments='',fmt=['%d','%d']+['%.9f']*6)

# Đồ họa. Một mẫu màu cam được giữ nguyên trong suốt bốn bước.
blue,orange,ink,gray,red='#107E83','#E65F16','#142E4C','#48617A','#B3355A'
x,dev,sq,z,y=[t.numpy() for t in (x,dev,sq,z,y)]
mu,var,den=map(float,(mu,var,den))
lim=2*np.ceil(max(4,max(abs(a).max() for a in [x,dev,z,y,z*gamma])+.3)/2)
def f(v): return "0,000" if abs(v)<.0005 else f'{v:.3f}'.replace('.',',').replace('-','−')
def label(u,v,s,size=15,c=ink,b=False,ha='left'):
    fig.text(u,v,s,va='center',ha=ha,fontsize=size,color=c,weight='bold' if b else 'normal')
def page(n,title,sub):
    global fig
    fig=plt.figure(figsize=(14,7.875),facecolor='white')
    label(.055,.925,f'BƯỚC  {n}  /  4',14,blue,True)
    label(.945,.925,f'MNIST    •    Lớp ẩn 1    •    Neuron {args.unit}    •    60 ảnh',13,gray,False,'right')
    label(.055,.827,title,26,ink,True)
    label(.055,.753,sub,15,gray)
    a=fig.add_axes([.858,.755,.086,.113])
    a.imshow(batch[0].reshape(28,28),cmap='gray',interpolation='nearest')
    a.set_xticks([]);a.set_yticks([])
    for s in a.spines.values():s.set(color=orange,linewidth=3)
def save(n,name,caption):
    label(.5,.067,caption,17,ink,True,'center')
    fig.savefig(out/f'{n:02d}_{name}.png',dpi=160)
    plt.close(fig)
def dots(a,cy,title,wide=False):
    left=.326 if not wide else .34
    ax=fig.add_axes([left,cy-.053,.61,.172 if wide else .135])
    ax.set_xlim(-lim,lim)
    ax.set_xticks(np.linspace(-lim,lim,7) if lim%3==0 else np.arange(-lim,lim+.1,2))
    ax.tick_params(labelsize=11,colors=gray)
    ax.set_yticks([])
    for side in ['top','left','right']:ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#90A6B6')
    # Xếp chồng các điểm gần nhau, giữ nguyên hoành độ.
    last=[]; heights=np.zeros(len(a))
    for i in np.argsort(a):
        row=next((r for r,end in enumerate(last) if a[i]-end>.015*lim*2),len(last))
        if row==len(last): last.append(a[i])
        last[row]=a[i]
        heights[i]=row+1
    ax.set_ylim(0,max(6,len(last)+1))
    ax.axvline(a.mean(),ls='--',lw=2,color=red)
    ax.scatter(a,heights,s=51,c=blue,edgecolor='white',linewidth=.6)
    ax.scatter(a[0],heights[0],s=130,c=orange,edgecolor='white',lw=1.3,zorder=5)
    if not wide:
        label(.055,cy+.049,title,16,ink,True)
        label(.055,cy-.003,f'μ = {f(a.mean())}     σ² = {f(a.var())}',13,gray)
        label(.055,cy-.051,'Ảnh đã chọn   '+f(a[0]),13,orange,True)
def legend():
    label(.34,.692,'●  Các ảnh khác',12,blue,True)
    label(.525,.692,'●  Ảnh đã chọn',12,orange,True)
    label(.72,.692,'┄  Trung bình',12,red,True)

page(1,'Tính trung bình của 60 giá trị','Mỗi ảnh đi qua cùng một neuron và tạo ra một giá trị trước chuẩn hóa.')
legend()
a=fig.add_axes([.052,.21,.235,.465])
a.imshow(np.pad(batch.numpy().reshape(10,6,28,28),((0,0),(0,0),(1,1),(1,1)),constant_values=1).transpose(0,2,1,3).reshape(300,180),cmap='gray',interpolation='nearest')
a.add_patch(plt.Rectangle((0,0),29,29,fill=False,lw=3,ec=orange)); a.axis('off')
dots(x,.445,'',True)
label(.345,.257,f'Ảnh đã chọn   {f(x[0])}',15,orange,True)
label(.68,.257,f'Trung bình   {f(mu)}',15,red,True)
save(1,'mean',f'Cộng 60 giá trị rồi chia cho 60      →      μ = {f(mu)}')

page(2,'Tính phương sai của 60 giá trị','Lấy từng giá trị trừ đi trung bình, bình phương độ lệch rồi lấy trung bình.')
for n,(a,title) in enumerate([(dev,'Độ lệch so với trung bình'),(sq,'Bình phương độ lệch')]):
    order=np.argsort(x)
    axis=fig.add_axes([.075+.472*n,.283,.389,.324])
    axis.bar(range(60),a[order],color=np.where(order==0,orange,blue),width=.82)
    axis.axhline(0,color=gray,lw=1)
    axis.set_xticks([])
    axis.spines[['top','bottom','right']].set_visible(False)
    axis.spines['left'].set_color('#90A6B6')
    axis.tick_params(colors=gray,labelsize=11)
    axis.set_title(title,fontsize=16,color=ink,pad=14,weight='bold')
    if n: axis.axhline(var,color=red,lw=2.3,ls='--')
label(.5,.45,'→',28,gray,True,'center')
label(.27,.196,f'{f(x[0])} − ({f(mu)}) ≈ {f(dev[0])}',15,orange,True,'center')
label(.74,.196,f'({f(dev[0])})² ≈ {f(sq[0])}',15,orange,True,'center')
save(2,'variance',f'Đường đỏ là trung bình của 60 bình phương độ lệch      →      σ² = {f(var)}')

page(3,'Đưa trung bình về 0 và phương sai về gần 1','Đọc từ trên xuống. Các hàng dùng chung thang đo để thấy vị trí và độ rộng thay đổi.')
legend()
dots(x,.575,'Giá trị ban đầu')
dots(dev,.388,'Trừ trung bình')
dots(z,.201,'Chia cho √(σ² + ε)')
save(3,'normalize',f'Ảnh đã chọn      ({f(x[0])} − {f(mu)}) / {f(den)}  ≈  {f(z[0])}')

page(4,'Co giãn và dịch chuyển','Mạng học hệ số γ để thay đổi độ rộng và β để dịch chuyển tâm phân phối.')
legend()
dots(z,.575,'Sau chuẩn hóa')
dots(gamma*z,.388,'Nhân với γ = '+f(gamma))
dots(y,.201,'Cộng thêm β = '+f(beta))
save(4,'scale_shift',f'Ảnh đã chọn      {f(gamma)} × {f(z[0])} + {f(beta)}  ≈  {f(y[0])}')
print('Đã lưu 4 hình và values.csv tại',out.resolve())
