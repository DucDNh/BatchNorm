"""python -m pip install numpy matplotlib
python mnist_minibatch.py
Lần đầu tải ảnh MNIST nếu chưa có trong data/MNIST/raw cạnh file này.
"""
from pathlib import Path
from urllib.request import urlopen
import gzip
import hashlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
SEED = 25520323
ROW, COL = 16, 17  # Đánh số hàng và cột từ 1, có thể chỉnh từ 1 đến 28.

def load_images():
    raw = ROOT / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    name = "train-images-idx3-ubyte"
    if (raw / name).exists():
        data = (raw / name).read_bytes()
    else:
        archive = raw / (name + ".gz")
        if not archive.exists():
            for base in ("https://ossci-datasets.s3.amazonaws.com/mnist/",
                         "https://storage.googleapis.com/cvdf-datasets/mnist/"):
                try:
                    with urlopen(base + archive.name, timeout=60) as response:
                        content = response.read()
                    if hashlib.md5(content).hexdigest() == "f68b3c2dcbeaaa9fbdd348bbdeb94873":
                        archive.write_bytes(content)
                        break
                except OSError:
                    continue
            else:
                raise RuntimeError("Không tải được MNIST. Kiểm tra mạng hoặc đặt file MNIST vào " + str(raw))
        data = gzip.decompress(archive.read_bytes())
    if len(data) != 16 + 60000*784 or data[:16].hex() != "000008030000ea600000001c0000001c":
        raise ValueError("File MNIST không đúng định dạng.")
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(60000, 28, 28)

# Mỗi hàng của X là một ảnh nhị phân. Mỗi cột là một vị trí pixel.
X = (load_images() > 127).reshape(-1, 784)
ids = np.random.default_rng(SEED).permutation(len(X))[:60]
B = X[ids]
assert 1 <= ROW <= 28 and 1 <= COL <= 28
k = (ROW-1)*28 + COL-1
# Với pixel nhị phân, x² = x nên Var(x) = E[x] - E[x]².
mu = X.mean(axis=0)
var = mu * (1-mu)
mb, vb = B.mean(axis=0), B.var(axis=0, ddof=0)
assert np.isclose(var[k], X[:, k].var())
print("Pixel", k+1, "Full:", mu[k], var[k], "Mini:", mb[k], vb[k])

navy, gray, red = "#132C49", "#48617A", "#DA233A"
fig = plt.figure(figsize=(14,8), facecolor="white")
def label(x,y,s,size=13,c=navy,b=False):
    fig.text(x,y,s,ha="center",va="center",color=c,fontsize=size,
             fontweight="bold" if b else "normal")

label(.5,.945,"Ước lượng trung bình và phương sai bằng mini-batch",23,navy,True)
label(.5,.885,"MNIST  •  60.000 ảnh huấn luyện  •  784 đặc trưng trên mỗi ảnh",14,gray)
label(.225,.794,"Một ảnh trong batch",17,navy,True)
label(.698,.794,"Mini-batch gồm 60 ảnh",17,red,True)

# Phóng to ảnh đầu tiên, khoanh đúng một pixel.
ax = fig.add_axes([.06,.215,.33,.55])
ax.imshow(X[ids[0]].reshape(28,28),cmap="binary",vmin=0,vmax=1,interpolation="nearest")
ax.set_xticks(np.arange(-.5,28,1))
ax.set_yticks(np.arange(-.5,28,1))
ax.tick_params(length=0,labelleft=False,labelbottom=False)
ax.grid(color="#a9b5c4",linewidth=.42)
for spine in ax.spines.values():
    spine.set_color("#9fabbc")
ax.add_patch(Rectangle((COL-1.5,ROW-1.5),1,1,ec=red,fc="#fa25376b",lw=2.5,zorder=5))
label(.225,.17,f"Pixel {k+1}  •  Hàng {ROW}, cột {COL}",13,red,True)
label(.225,.117,"28 × 28 pixel  =  784 giá trị đầu vào",12,gray)

# 6 hàng × 10 cột chỉ là bố cục hiển thị. Mỗi ô là một ảnh hoàn chỉnh.
ax = fig.add_axes([.438,.215,.52,.55])
for i, image in enumerate(B.reshape(-1,28,28)):
    r,c = divmod(i,10)
    x,y = c*32,r*32
    ax.imshow(image,cmap="binary",vmin=0,vmax=1,interpolation="nearest",
              extent=(x,x+28,y+28,y),origin="upper")
    ax.add_patch(Rectangle((x,y),28,28,fill=False,ec="#ccd5df",lw=.55))
    ax.add_patch(Rectangle((x+COL-1,y+ROW-1),1,1,fill=False,ec=red,lw=.95))
ax.set(xlim=(-3,319),ylim=(191,-3),aspect="equal")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_color(red)
    spine.set_linewidth(2.5)
label(.698,.17,f"Cùng vị trí trên 60 ảnh  •  {int(B[:,k].sum())} pixel có giá trị 1",13,navy,True)
label(.698,.117,fr"Mini-batch (60)     $\mu_B={mb[k]:.4f}$      $\sigma_B^2={vb[k]:.4f}$",13,red)
label(.698,.065,fr"Toàn tập (60.000)     $\mu={mu[k]:.4f}$      $\sigma^2={var[k]:.4f}$",13,gray)
fig.savefig(ROOT/"mnist_minibatch.png",dpi=200)
plt.show()
