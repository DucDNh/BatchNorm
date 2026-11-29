## Kết quả chính (cifar10, 2 seed, 100 epoch, base_lr = 0.1)

### Bảng kiểu Hình 3 (mốc = độ chính xác tối đa trung bình của Inception)

| Model | lr | Steps to 89.5% | Max acc | Final acc | Final top-5 | Phát tán |
|---|---|---|---|---|---|---|
| inception | 0.1 | 34,650 (1/2) | 89.53 ± 0.08% | 89.12 ± 0.21% | 99.67 ± 0.03% | 0/2 nổ, 0/2 kẹt ở mức đoán mò |
| bn_baseline | 0.1 | 19,500 (2/2) | 91.75 ± 0.19% | 91.61 ± 0.20% | 99.75 ± 0.02% | 0/2 nổ, 0/2 kẹt ở mức đoán mò |

### Số bước để đạt các mốc độ chính xác (trung bình trên các seed đạt được; k/S = số seed đạt)

| Model | 50% | 60% | 70% | 80% | 85% |
|---|---|---|---|---|---|
| inception | 1,125 (2/2) | 1,725 (2/2) | 3,600 (2/2) | 7,575 (2/2) | 13,425 (2/2) |
| bn_baseline | 375 (2/2) | 600 (2/2) | 1,275 (2/2) | 3,975 (2/2) | 8,175 (2/2) |

### Single / flip-TTA ('multicrop' thu nhỏ) / Ensemble (kiểu Hình 4), top-1 | top-5

| Model | #net | Single | Single + flip | Ensemble | Ensemble + flip |
|---|---|---|---|---|---|
| inception | 2 | 89.12% / 99.67% | 89.64% / 99.72% | 90.43% / 99.74% | 90.56% / 99.76% |
| bn_baseline | 2 | 91.61% / 99.75% | 92.22% / 99.78% | 92.96% / 99.80% | 93.30% / 99.82% |

### BN: thống kê running-average (đang dùng khi eval) vs thống kê quần thể tính lại (Algorithm 2)

| Model | Test acc cuối (running) | Test acc cuối (tính lại) | Chênh lệch |
|---|---|---|---|
| bn_baseline | 91.61 ± 0.20% | 91.73 ± 0.16% | +0.12% |

