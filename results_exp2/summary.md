# Experiment 2

Validation accuracy. Mean ± population SD across completed seeds; one seed shows only its value.

| Model | Completed | Best top-1 | Final top-1 | Final top-5 | Final loss |
|---|---:|---:|---:|---:|---:|
| inception | 1/1 | 54.28% | 54.28% | 94.30% | 1.2844 |
| bn_baseline | 1/1 | 57.46% | 57.46% | 95.14% | 1.1962 |
| bn_x5 | 1/1 | 67.46% | 67.46% | 97.30% | 0.9056 |
| bn_x15 | 1/1 | 78.44% | 78.44% | 98.94% | 0.6219 |
| bn_x30 | 1/1 | 83.04% | 82.86% | 99.18% | 0.4880 |

First observed validation step, averaged over reaching seeds (reached/attempted).

| Model | 50% | 60% | 70% | 80% | 85% |
|---|---:|---:|---:|---:|---:|
| inception | 3,861 (1/1) | — (0/1) | — (0/1) | — (0/1) | — (0/1) |
| bn_baseline | 2,808 (1/1) | — (0/1) | — (0/1) | — (0/1) | — (0/1) |
| bn_x5 | 702 (1/1) | 1,404 (1/1) | — (0/1) | — (0/1) | — (0/1) |
| bn_x15 | 351 (1/1) | 702 (1/1) | 1,755 (1/1) | — (0/1) | — (0/1) |
| bn_x30 | 351 (1/1) | 702 (1/1) | 1,053 (1/1) | 2,457 (1/1) | — (0/1) |

Final CIFAR test accuracy. Single values are averaged over completed seeds.

| Model | Nets | Single top-1 / top-5 | Flip top-1 / top-5 | Ensemble top-1 / top-5 | Ensemble + flip | BN recal top-1 |
|---|---:|---:|---:|---:|---:|---:|
| inception | 1 | 53.00% / 94.88% | 53.21% / 94.90% | — | — | — |
| bn_baseline | 1 | 56.70% / 95.19% | 57.04% / 95.44% | — | — | 57.33% |
| bn_x5 | 1 | 67.18% / 97.56% | 67.94% / 97.73% | — | — | 67.22% |
| bn_x15 | 1 | 76.99% / 98.72% | 78.33% / 98.89% | — | — | 77.46% |
| bn_x30 | 1 | 82.38% / 99.13% | 83.58% / 99.15% | — | — | 82.28% |
