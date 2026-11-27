# SVM with 5 Optimizers (From Scratch)

Binary classification using a **soft-margin Support Vector Machine** with **degree-2 polynomial features**. The model is trained by minimizing the **hinge loss with L2 regularization** using five gradient-based optimizers implemented manually in **NumPy**. Each optimizer has its own Jupyter Notebook, and a main notebook compares all of them.

## Notebooks

| # | Notebook | Content |
|---|----------|---------|
| 0 | [`00_Main_Comparison.ipynb`](00_Main_Comparison.ipynb) | **Main notebook**: all 5 optimizers side by side (metrics table, loss curves, decision boundaries) |
| 1 | [`01_Batch_Gradient_Descent.ipynb`](01_Batch_Gradient_Descent.ipynb) | Batch Gradient Descent |
| 2 | [`02_Stochastic_Gradient_Descent.ipynb`](02_Stochastic_Gradient_Descent.ipynb) | Stochastic Gradient Descent |
| 3 | [`03_MiniBatch_GD_with_Momentum.ipynb`](03_MiniBatch_GD_with_Momentum.ipynb) | Mini-Batch GD + Momentum (β = 0.9) |
| 4 | [`04_RMSprop.ipynb`](04_RMSprop.ipynb) | RMSprop |
| 5 | [`05_Adam.ipynb`](05_Adam.ipynb) | Adam (with bias correction) |

Every notebook is committed **with its outputs** (printed metrics and plots), so the results show directly on GitHub.

## Pipeline

1. **Dataset**: 100 synthetic 2D points generated with NumPy (fixed seed). The label is +1 inside a noisy circle and -1 outside, so the classes are not linearly separable. No internet connection is needed.
2. **Preprocessing**: `PolynomialFeatures(degree=2)` → `StandardScaler`, then the bias column is reset to 1.
3. **Model**: A linear SVM in the polynomial feature space with decision function `f(x) = wᵀx`, predicting `sign(f(x))`.
4. **Loss**: `J(w) = (1/m) Σ max(0, 1 − yᵢ·wᵀxᵢ) + (λ/2)‖w‖²` with λ = 0.01. The bias is not regularized.
5. **Gradient (sub-gradient)**: `∇J = −(1/m) Σ_{yᵢwᵀxᵢ<1} yᵢxᵢ + λw`, computed by hand with no ML training libraries.
6. **Evaluation**: Loss, Accuracy, Precision, Recall, F1 Score and the number of support vectors, all computed from the confusion matrix.
7. **Visualization**: The loss curve over epochs, and the decision boundary (`wᵀx = 0`) with its margins (`wᵀx = ±1`).

## Update Rules

| Optimizer | Update |
|-----------|--------|
| GD / SGD | `w = w − η·g` |
| Momentum | `v = β·v + η·g`, then `w = w − v` |
| RMSprop | `s = β·s + (1−β)·g²`, then `w = w − η·g / (√s + ε)` |
| Adam | `m = β₁·m + (1−β₁)·g`, `v = β₂·v + (1−β₂)·g²`, `m̂ = m/(1−β₁ᵗ)`, `v̂ = v/(1−β₂ᵗ)`, then `w = w − η·m̂ / (√v̂ + ε)` |

## Results

| Optimizer | Loss | Accuracy | Precision | Recall | F1 |
|-----------|------|----------|-----------|--------|----|
| Batch GD | 0.1244 | 0.99 | 1.0000 | 0.9737 | 0.9867 |
| SGD | 0.1236 | 0.99 | 1.0000 | 0.9737 | 0.9867 |
| Mini-Batch + Momentum | 0.1268 | 0.97 | 0.9730 | 0.9474 | 0.9600 |
| RMSprop | 0.1236 | 0.97 | 0.9730 | 0.9474 | 0.9600 |
| Adam | **0.1235** | **0.99** | **1.0000** | **0.9737** | **0.9867** |

## Requirements

```
numpy
matplotlib
scikit-learn
```

## How to Run

Open any notebook in Kaggle, Colab or Jupyter and choose **Run All**. Each notebook stands on its own and finishes in a few seconds.
