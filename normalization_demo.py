"""Chạy trong VS Code: python normalization_demo.py
Cài đặt: python -m pip install numpy matplotlib
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# Mỗi hàng là một mẫu, mỗi cột là một đặc trưng.
rng = np.random.default_rng(25520323)
X = rng.multivariate_normal([3.2, 5.8], [[1, 1.24], [1.24, 2.25]], size=60)
eps = 1e-8
H = X - X.mean(axis=0)

# 1. ZCA Whitening: dùng cả hiệp phương sai giữa hai đặc trưng.
C = H.T @ H / len(X)
values, Q = np.linalg.eigh(C)
W = Q @ np.diag(1 / np.sqrt(values.clip(min=0) + eps)) @ Q.T
Z = H @ W

# 2. Chuẩn hóa riêng từng cột, tương ứng bước 3 của BN khi huấn luyện.
S = H / np.sqrt(X.var(axis=0) + eps)

def corr(A):
    return np.corrcoef(A.T)[0, 1]

for name, A in [('Input', X), ('ZCA', Z), ('Per feature', S)]:
    print(name, 'mean:', A.mean(0).round(4), 'var:', A.var(0).round(4),
          'correlation:', round(corr(A), 4))

navy, green, orange, gray = '#142F4C', '#007D77', '#CE571F', '#54677F'
fig = plt.figure(figsize=(13, 8), facecolor='white')
fig.text(.30, .94, 'Trước chuẩn hóa', ha='center', fontsize=18, weight='bold', color=navy)
fig.text(.79, .94, 'Sau chuẩn hóa', ha='center', fontsize=18, weight='bold', color=navy)

def axes(left, bottom, height, xlim, ylim, xlabel, ylabel):
    ax = fig.add_axes([left, bottom, .35, height])
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis('off')
    for start, end in [((xlim[0],0),(xlim[1],0)), ((0,ylim[0]),(0,ylim[1]))]:
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', lw=1.4, color=navy))
    ax.annotate(xlabel, (xlim[1],0), xytext=(-2,-17), textcoords='offset points',
                ha='right', fontsize=12, color=navy)
    ax.annotate(ylabel, (0,ylim[1]), xytext=(-8,-7), textcoords='offset points',
                ha='right', fontsize=11, color=navy)
    ax.annotate('(0, 0)', (0,0), xytext=(-6,-15), textcoords='offset points',
                ha='right', color=gray, fontsize=9,
                bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1))
    return ax

def arrow(y, title, subtitle):
    fig.add_artist(FancyArrowPatch((.475,y),(.605,y), transform=fig.transFigure,
                   arrowstyle='-|>', mutation_scale=21, color=navy, lw=2))
    fig.text(.54,y+.033,title,ha='center',fontsize=13,weight='bold',color=navy)
    fig.text(.54,y-.052,subtitle,ha='center',fontsize=11,color=gray)

# Hàng trên: mỗi điểm là một cặp tọa độ. Tỉ lệ hai trục bằng nhau.
for left, A, name in [(.125,X,'x'), (.615,Z,'z')]:
    lo = min(-1, A.min()-.55)
    hi = max(1, A.max()+.55)
    if A is Z:
        hi = max(abs(lo),hi)
        lo = -hi
    ax = axes(left,.53,.37,(lo,hi),(lo,hi),f'${name}_1$',f'${name}_2$')
    ax.set_aspect('equal')
    ax.scatter(*A.T, s=40, color=green, alpha=.85, edgecolors='white', linewidth=.55)
    ax.text(.5,-.08, f'Tương quan  r = {abs(corr(A)) if abs(corr(A)) < .001 else corr(A):.3f}',
            transform=ax.transAxes, ha='center', color=gray, fontsize=11)
arrow(.72,'ZCA Whitening','Đồng thời 2 chiều')
fig.add_artist(plt.Line2D([.055,.95],[.455,.455],transform=fig.transFigure,color='#d7dfe7'))

# Hàng dưới: ước lượng mật độ bằng nhân Gaussian từ chính các mẫu.
def kde(v, grid):
    h = .52 * v.std()
    u = (grid[:,None] - v[None,:]) / h
    return np.exp(-.5*u**2).mean(axis=1)/(h*np.sqrt(2*np.pi))

for left,A,lim in [(.125,X,(-1,11.5)),(.615,S,(-4.6,4.6))]:
    ax = axes(left,.115,.275,lim,(-.055,.475),'Giá trị','Mật độ')
    grid = np.linspace(*lim,600)
    for j,color,style in [(0,green,'-'),(1,orange,'--')]:
        density = kde(A[:,j],grid)
        ax.fill_between(grid,density,alpha=.08,color=color)
        ax.plot(grid,density,style,color=color,lw=2.8,label=f'Đặc trưng {j+1}')
    if A is X:
        ax.legend(loc='upper right', frameon=False, fontsize=10)
    ax.text(.5,-.18, f'Tương quan giữa hai đặc trưng  r = {corr(A):.3f}',
            transform=ax.transAxes, ha='center', color=gray, fontsize=10.5)
arrow(.255,'Chuẩn hóa','Từng đặc trưng')
out = Path(__file__).resolve().with_name('normalization_demo.png')
fig.savefig(out, dpi=200)
print(out)
plt.show()
