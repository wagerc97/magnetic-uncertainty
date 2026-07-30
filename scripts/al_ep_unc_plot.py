"""
Reproduces the aleatoric/epistemic uncertainty plot.
Shows:
  - Ground truth: sin(0.3 * pi * x)
  - Training data: sampled from low-uncertainty regions (x in [0,2] and [9,12])
  - Shaded uncertainty regions:
      green  = Low Aleatoric Uncertainty (x in [0,2])
      white  = High Epistemic Uncertainty, No Training Data (x in [2,9])
      pink   = High Aleatoric Uncertainty (x in [9,12])
  - GP posterior mean + confidence band (epistemic)
"""

import os, sys 
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _root not in sys.path:
    sys.path.insert(0, _root)
print(f"Project root added to python path:\n{_root}")


import numpy as np
import matplotlib.pyplot as plt
from src.evaluation.styles import pyplot_style as ps 

rng = np.random.default_rng(1)

# ── Domain ────────────────────────────────────────────────────────────────────

a, b, c, d = 0, 3, 7, 10
IDX = [(a, b), (b, c), (c, d)]  # low-aleatoric, high-epistemic, high-aleatoric

x_full = np.linspace(a, d, 500)

# ── Ground truth ──────────────────────────────────────────────────────────────
def f(x):
    return np.sin(0.3 * np.pi * x)

y_true = f(x_full)

# ── Training data ─────────────────────────────────────────────────────────────
# Low-aleatoric region  x in [0, 2]  → small noise
n_left = 12
left_start, left_end = IDX[0]
x_left = rng.uniform(left_start, left_end, n_left)
y_left = f(x_left) + rng.normal(0, 0.04, n_left)

# High-aleatoric region x in [9, 12] → larger noise
n_right = 15
right_start, right_end = IDX[2]
x_right = rng.uniform(right_start, right_end, n_right)
y_right = f(x_right) + rng.normal(0, 0.25, n_right)

x_train = np.concatenate([x_left, x_right])
y_train = np.concatenate([y_left, y_right])

# ── GP posterior (epistemic uncertainty band) ─────────────────────────────────
# Simple RBF kernel GP for illustration purposes.
def rbf_kernel(X1, X2, length_scale=1.2, var=0.6):
    diff = X1[:, None] - X2[None, :]
    return var * np.exp(-0.5 * (diff / length_scale) ** 2)

noise_var_left  = 0.04 ** 2
noise_var_right = 0.25 ** 2
noise_var = np.where(x_train < IDX[2][0], noise_var_left, noise_var_right)

K_tt = rbf_kernel(x_train, x_train) + np.diag(noise_var)
K_xt = rbf_kernel(x_full, x_train)
K_xx = rbf_kernel(x_full, x_full)

K_tt_inv = np.linalg.solve(K_tt, np.eye(len(x_train)))
mu_post  = K_xt @ K_tt_inv @ y_train
var_post = np.diag(K_xx - K_xt @ K_tt_inv @ K_xt.T)
std_post = np.sqrt(np.clip(var_post, 0, None))

# ── Figure ────────────────────────────────────────────────────────────────────

with ps.style("single"):

    fig, ax = plt.subplots(figsize=(5, 3))
    
    # Background shading
    ax.axvspan(*IDX[0], alpha=0.18, color="green", zorder=0)
    ax.axvspan(*IDX[1], alpha=0.08, color="grey", zorder=0)
    ax.axvspan(*IDX[2], alpha=0.18, color="red", zorder=0)
    
    # GP confidence band (epistemic)
    ax.fill_between(x_full,
                    mu_post - 2 * std_post,
                    mu_post + 2 * std_post,
                    color="steelblue", alpha=0.20, label="_nolegend_")
    ax.plot(x_full, mu_post, color="steelblue", lw=1.2, alpha=0.5, label="_nolegend_")
    
    # Ground truth
    ax.plot(x_full, y_true, color="red", lw=2.0, label="Ground truth")
    
    # Training data
    ax.scatter(x_train, y_train, s=18, color="black", marker=".",
            zorder=5, label="Training data")
    
    # ── Annotations ───────────────────────────────────────────────────────────────
    kw = dict(ha="center", va="top", fontsize=9.5)
    ax.text((left_start + left_end) / 2, 1.52, "Low Aleatoric\nUncertainty",
            color="darkgreen", **kw)
    ax.text((IDX[1][0] + IDX[1][1]) / 2, 1.52,
            "High Epistemic Uncertainty\n(No Training Data)",
            color="dimgray", **kw)
    ax.text((right_start + right_end) / 2, 1.52, "High Aleatoric\nUncertainty",
            color="darkred", **kw)
    
    # ── Axes formatting ───────────────────────────────────────────────────────────
    ax.set_xlim(a, d)
    ax.set_ylim(-1, 1.65)
    ax.set_xlabel("$x$", fontsize=12)
    ax.set_ylabel(r"$\sin(0.3 \times \pi \times x)$", fontsize=11)
    ax.set_xticks(range(0, d+1, 2))
    ax.legend(loc="lower left", fontsize=9, framealpha=0.8)
    
    plt.tight_layout()
    here = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(here, "al_ep_unc_plot.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {filepath}")

if __name__ == "__main__":
    pass 
    