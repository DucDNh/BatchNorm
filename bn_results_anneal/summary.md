## Kết quả chính (cifar10, 3 seed, 40 epoch, base_lr = 0.1)

### Bảng kiểu Hình 3 (mốc = độ chính xác tối đa trung bình của Inception)

| Model | lr | Steps to 84.2% | Max acc | Final acc | Final top-5 | Phát tán |
|---|---|---|---|---|---|---|
| inception | 0.1 | 10,800 (2/3) | 84.17 ± 1.57% | 83.67 ± 1.22% | 99.35 ± 0.03% | 0/3 nổ, 0/3 kẹt ở mức đoán mò |
| bn_baseline | 0.1 | 5,000 (3/3) | 90.15 ± 0.14% | 89.99 ± 0.18% | 99.72 ± 0.02% | 0/3 nổ, 0/3 kẹt ở mức đoán mò |

### Số bước để đạt các mốc độ chính xác (trung bình trên các seed đạt được; k/S = số seed đạt)

| Model | 50% | 60% | 70% | 80% | 85% |
|---|---|---|---|---|---|
| inception | 1,050 (3/3) | 1,900 (3/3) | 3,450 (3/3) | 7,750 (3/3) | 13,050 (2/3) |
| bn_baseline | 450 (3/3) | 500 (3/3) | 1,300 (3/3) | 2,850 (3/3) | 5,500 (3/3) |

### Single / flip-TTA ('multicrop' thu nhỏ) / Ensemble (kiểu Hình 4), top-1 | top-5

| Model | #net | Single | Single + flip | Ensemble | Ensemble + flip |
|---|---|---|---|---|---|
| inception | 3 | 83.66% / 99.35% | 84.14% / 99.44% | 86.43% / 99.54% | 86.40% / 99.58% |
| bn_baseline | 3 | 89.99% / 99.71% | 90.97% / 99.76% | 91.95% / 99.81% | 92.35% / 99.84% |

### BN: thống kê running-average (đang dùng khi eval) vs thống kê quần thể tính lại (Algorithm 2)

| Model | Test acc cuối (running) | Test acc cuối (tính lại) | Chênh lệch |
|---|---|---|---|
| bn_baseline | 89.99 ± 0.18% | 90.15 ± 0.16% | +0.16% |

