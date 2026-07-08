"""
Unified Auxetic Structure — GPR + SHAP + Anchored PDP/ICE Analysis
Paper IV: 5D parameterisation (L12, h34, h5, h6, t)
Place ML_Data_Agg_3.0.2.xlsx in the repository root, then run this script.
Separated from the optimisation pipeline (auxetic_pipeline_v22.py) by design.
v5: enlarged fonts throughout + explicit color-bar labels for print legibility.

v3 additions vs v2:
  - LOO-CV parity plots (one per target, saved as PDF)
  - Combined two-panel parity figure for paper (GPR_SEA | GPR_εM)
  - Exact mean |SHAP| printed per target
  - Full 5×5 interaction matrix printed as table
  - Top-5 interaction pairs printed per target
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap

# Print-readability: larger default fonts (reviewer comments on figure legibility)
plt.rcParams.update({"font.size":14,"axes.titlesize":17,"axes.labelsize":16,"xtick.labelsize":14,"ytick.labelsize":14,"legend.fontsize":14,"figure.titlesize":20})

# ============================================================
# CONFIG
# ============================================================
FILE_PATH    = "ML_Data_Agg_3.0.2.xlsx"
SHEET        = "SEA"
FEATURE_COLS = ["L12", "h34", "h5", "h6", "t"]
T_MIN_FILTER = 0.8
Z_THRESH     = 3.0

# Display labels in thesis order (most structural → geometric)
THESIS_ORDER   = ["t", "L₁₂", "h₃₄", "h₅", "h₆"]
label_to_index = {"t": 4, "L₁₂": 0, "h₃₄": 1, "h₅": 2, "h₆": 3}
index_to_label = {v: k for k, v in label_to_index.items()}

# Real-scale ranges for PDP/ICE grids (from training data)
# h34 has a data void in (0, 4.6925) — DAH = 0 exactly, RH ≥ 4.6925
REAL_RANGES = {
    0: (3.06,  11.98),   # L12
    1: (0.0,   27.72),   # h34  (includes DAH=0 and full RH range)
    2: (2.89,  30.38),   # h5
    3: (1.36,   8.60),   # h6
    4: (0.80,   2.19),   # t
}

TARGETS = [
    {"col": "SEA",     "label": "SEA (J·kg⁻¹)",               "unit": "J·kg⁻¹",          "log": True},
    {"col": "Epsilon", "label": r"$\varepsilon_M$ (W·K⁻¹·kg⁻¹)", "unit": "W·K⁻¹·kg⁻¹",   "log": True},
]

# ============================================================
# HELPERS
# ============================================================
def compute_ice_raw(model, X_real, feature_idx, grid, scaler, log_target=False):
    ice = []
    for val in grid:
        X_temp = X_real.copy()
        X_temp[:, feature_idx] = val
        preds = model.predict(scaler.transform(X_temp))
        if log_target:
            preds = np.exp(preds)
        ice.append(preds)
    return np.array(ice).T   # (n_samples, n_grid)

def compute_pdp_ice_plain(model, X_real, feature_idx, grid, scaler, log_target=False):
    ice = compute_ice_raw(model, X_real, feature_idx, grid, scaler, log_target)
    return ice.mean(axis=0), ice

def compute_pdp_ice_anchored(model, X_real, feature_idx, grid, scaler, log_target=False):
    """Anchored ICE: each curve shifted so it passes through zero at the midpoint."""
    ice = compute_ice_raw(model, X_real, feature_idx, grid, scaler, log_target)
    mid = len(grid) // 2
    ice_a = ice - ice[:, mid:mid+1]
    return ice_a.mean(axis=0), ice_a

def pairwise_interaction_score(model, X_real, feat_i, feat_j, scaler,
                                n_grid=20, log_target=False):
    lo, hi     = REAL_RANGES[feat_i]
    grid       = np.linspace(lo, hi, n_grid)
    ice        = compute_ice_raw(model, X_real, feat_i, grid, scaler, log_target)
    ice_range  = ice.max(axis=1) - ice.min(axis=1)
    other_vals = X_real[:, feat_j]
    return abs(np.corrcoef(ice_range, other_vals)[0, 1])

def plot_parity(ax, y_true, y_pred, label, unit, r2, rmse, mae, color):
    """Single parity axis — call once per target."""
    ax.scatter(y_true, y_pred, color=color, alpha=0.65, s=28, edgecolors="white",
               linewidths=0.4, zorder=3)
    lo = min(y_true.min(), y_pred.min()) * 0.92
    hi = max(y_true.max(), y_pred.max()) * 1.08
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, zorder=2, label="Perfect prediction")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Simulated {label}", fontsize=15)
    ax.set_ylabel(f"LOO-CV predicted {label}", fontsize=15)
    ax.set_title(label, fontsize=16, fontweight="bold")
    stats_str = (f"$R^2$ = {r2:.2f}\n"
                 f"RMSE = {rmse:.2f} {unit}")
    ax.text(0.05, 0.95, stats_str, transform=ax.transAxes,
            fontsize=13, verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))
    ax.set_aspect("equal", "box")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=13)
    ax.legend(fontsize=12, loc="lower right")

# ============================================================
# LOAD & PREPROCESS (once — both targets share the same X)
# ============================================================
df = pd.read_excel(FILE_PATH, sheet_name=SHEET)
df.columns = df.columns.str.strip()
df = df.dropna(subset=FEATURE_COLS + ["SEA", "Epsilon"])
df = df[df["t"] >= T_MIN_FILTER].reset_index(drop=True)

# Joint outlier removal on log(SEA) + Epsilon (matches pipeline)
mask = (np.abs(stats.zscore(np.column_stack([np.log(df["SEA"].values),
                                              df["Epsilon"].values]))) < Z_THRESH).all(axis=1)
df = df[mask].reset_index(drop=True)

X_real = df[FEATURE_COLS].values
print(f"Training samples: n={len(df)}  "
      f"DAH={(df['h34'] < 1).sum()}  RH={(df['h34'] >= 1).sum()}")

scaler = StandardScaler()
X      = scaler.fit_transform(X_real)
kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(1e-3)

# Storage for combined parity figure (built after loop)
parity_store = {}

# ============================================================
# MAIN LOOP — one full analysis per target
# ============================================================
for cfg in TARGETS:
    y_raw = df[cfg["col"]].values
    y     = np.log(y_raw) if cfg["log"] else y_raw

    print(f"\n{'='*60}")
    print(f"  TARGET: {cfg['label']}")
    print(f"{'='*60}")

    # ── LOO-CV ──────────────────────────────────────────────
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                   n_restarts_optimizer=3, random_state=42)
    y_true_log, y_pred_log = [], []
    for train, test in LeaveOneOut().split(X):
        gpr.fit(X[train], y[train])
        y_pred_log.append(gpr.predict(X[test])[0])
        y_true_log.append(y[test][0])

    y_pred_raw = np.exp(y_pred_log) if cfg["log"] else np.array(y_pred_log)
    y_true_raw = np.exp(y_true_log) if cfg["log"] else np.array(y_true_log)

    rmse = np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))
    mae  = mean_absolute_error(y_true_raw, y_pred_raw)
    r2   = r2_score(y_true_raw, y_pred_raw)

    print(f"\nLOO-CV Accuracy — {cfg['label']}")
    print(f"  RMSE : {rmse:.4f}  {cfg['unit']}")
    print(f"  MAE  : {mae:.4f}  {cfg['unit']}")
    print(f"  R²   : {r2:.4f}")

    # Store for combined figure
    parity_store[cfg["col"]] = dict(
        y_true=y_true_raw, y_pred=y_pred_raw,
        label=cfg["label"], unit=cfg["unit"],
        r2=r2, rmse=rmse, mae=mae
    )

    # ── Individual parity plot ───────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    color = "#4472C4" if cfg["col"] == "SEA" else "#ED7D31"
    plot_parity(ax, y_true_raw, y_pred_raw,
                cfg["label"], cfg["unit"], r2, rmse, mae, color)
    plt.tight_layout()
    plt.savefig(f"Parity_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved: Parity_{cfg['col']}.pdf")

    # Refit on full dataset for interpretation
    gpr.fit(X, y)

    # ── FIGURE A — SHAP Summary & Bar ───────────────────────
    explainer   = shap.KernelExplainer(gpr.predict, X)
    shap_values = explainer.shap_values(X)
    thesis_idx  = [label_to_index[f] for f in THESIS_ORDER]
    shap_thesis = shap_values[:, thesis_idx]
    X_thesis    = X[:, thesis_idx]

    # Print exact mean |SHAP| values (ranked)
    mean_shap = np.abs(shap_thesis).mean(axis=0)
    print(f"\nMean |SHAP| — {cfg['label']}")
    print(f"  {'Feature':<8}  {'Mean|SHAP|':>12}")
    print(f"  {'-'*22}")
    for feat, val in sorted(zip(THESIS_ORDER, mean_shap), key=lambda x: -x[1]):
        print(f"  {feat:<8}  {val:>12.5f}")

    # SHAP beeswarm
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_thesis, X_thesis, feature_names=THESIS_ORDER,
                      sort=False, show=False)
    plt.title(f"SHAP Summary — {cfg['label']}", fontsize=20)
    plt.tight_layout()
    plt.savefig(f"SHAP_summary_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    # SHAP bar
    bar_colors = plt.cm.YlOrRd(mean_shap / mean_shap.max())
    plt.figure(figsize=(7, 4.2))
    plt.barh(THESIS_ORDER, mean_shap, color=bar_colors)
    plt.tick_params(labelsize=22)
    plt.xlabel("Mean |SHAP value|", fontsize=20)
    plt.title(f"Mean SHAP Values — {cfg['label']}", fontsize=22)
    plt.gca().invert_yaxis()
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"SHAP_bar_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    # ── FIGURE B — Plain PDP + ICE ──────────────────────────
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    axes = axes.flatten()
    for i, feat in enumerate(THESIS_ORDER):
        idx      = label_to_index[feat]
        lo, hi   = REAL_RANGES[idx]
        grid     = np.linspace(lo, hi, 25)
        pdp, ice = compute_pdp_ice_plain(gpr, X_real, idx, grid, scaler,
                                          log_target=cfg["log"])
        for row in ice:
            axes[i].plot(grid, row, color="gray", alpha=0.25, linewidth=0.7)
        axes[i].plot(grid, pdp, color="red", linewidth=2, label="PDP")
        axes[i].set_title(f"PDP & ICE: {feat}", fontsize=17)
        axes[i].set_xlabel(f"{feat} (real scale)", fontsize=16)
        axes[i].tick_params(labelsize=14)
        axes[i].set_ylabel(cfg["label"], fontsize=16)
        axes[i].legend(fontsize=14)
    axes[-1].set_visible(False)
    plt.suptitle(f"PDP & ICE — {cfg['label']}", fontsize=20)
    plt.tight_layout()
    plt.savefig(f"PDP_ICE_plain_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    # ── FIGURE C — Pairwise Interaction Heatmap ─────────────
    print(f"\nComputing 5×5 interaction matrix — {cfg['label']}...")
    N_feat = X_real.shape[1]
    interaction_matrix = np.zeros((N_feat, N_feat))
    for i in range(N_feat):
        for j in range(N_feat):
            if i != j:
                interaction_matrix[i, j] = pairwise_interaction_score(
                    gpr, X_real, i, j, scaler, log_target=cfg["log"])
        print(f"  Done: {index_to_label[i]}")

    # Print full matrix
    print(f"\nPairwise Interaction Matrix — {cfg['label']}")
    header = f"  {'':>6}" + "".join(f"  {index_to_label[j]:>6}" for j in range(N_feat))
    print(header)
    for i in range(N_feat):
        row = f"  {index_to_label[i]:>6}" + "".join(
            f"  {interaction_matrix[i,j]:>6.3f}" for j in range(N_feat))
        print(row)

    # Print top 5 pairs
    print(f"\nTop 5 interaction pairs — {cfg['label']}")
    pairs = []
    for i in range(N_feat):
        for j in range(N_feat):
            if i != j:
                pairs.append((interaction_matrix[i, j], index_to_label[i], index_to_label[j]))
    for val, fi, fj in sorted(pairs, reverse=True)[:5]:
        print(f"  {fi} ↔ {fj}:  {val:.4f}")

    # Heatmap plot
    feat_names = [index_to_label[i] for i in range(N_feat)]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(interaction_matrix, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(N_feat)); ax.set_xticklabels(feat_names, fontsize=12)
    ax.set_yticks(range(N_feat)); ax.set_yticklabels(feat_names, fontsize=12)
    ax.set_xlabel("Colored by →", fontsize=11)
    ax.set_ylabel("Feature →", fontsize=11)
    plt.colorbar(im, ax=ax, label="|ICE-range correlation|")
    for i in range(N_feat):
        for j in range(N_feat):
            val = interaction_matrix[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color="black" if val < 0.5 else "white")
    ax.set_title(f"Pairwise Interaction Strength — {cfg['label']}", fontsize=17)
    plt.tight_layout()
    plt.savefig(f"Interaction_heatmap_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    # Auto-select coloring variable per feature
    COLOR_BY = {}
    print(f"\nAuto-selected COLOR_BY — {cfg['label']}:")
    for i in range(N_feat):
        scores    = interaction_matrix[i].copy()
        scores[i] = -1
        best_j    = int(np.argmax(scores))
        COLOR_BY[index_to_label[i]] = best_j
        print(f"  {index_to_label[i]} → colored by {index_to_label[best_j]} "
              f"(score={interaction_matrix[i, best_j]:.3f})")

    # ── FIGURE D — Anchored ICE ──────────────────────────────
    ice_cache = {}
    ymin_all, ymax_all = np.inf, -np.inf
    for feat in THESIS_ORDER:
        idx      = label_to_index[feat]
        lo, hi   = REAL_RANGES[idx]
        grid     = np.linspace(lo, hi, 25)
        pdp, ice = compute_pdp_ice_anchored(gpr, X_real, idx, grid, scaler,
                                             log_target=cfg["log"])
        ice_cache[feat] = (grid, pdp, ice)
        ymin_all = min(ymin_all, ice.min(), pdp.min())
        ymax_all = max(ymax_all, ice.max(), pdp.max())
    pad      = (ymax_all - ymin_all) * 0.05
    ymin_all -= pad
    ymax_all += pad

    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    axes = axes.flatten()
    for i, feat in enumerate(THESIS_ORDER):
        ax             = axes[i]
        grid, pdp, ice = ice_cache[feat]
        idx            = label_to_index[feat]
        color_idx      = COLOR_BY[feat]
        color_vals     = X_real[:, color_idx]
        norm           = plt.Normalize(color_vals.min(), color_vals.max())
        cmap           = plt.cm.viridis
        for j, row in enumerate(ice):
            ax.plot(grid, row, color=cmap(norm(color_vals[j])),
                    alpha=0.35, linewidth=0.7)
        ax.plot(grid, pdp, color="red", linewidth=2.5, linestyle="--", label="PDP")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_ylim(ymin_all, ymax_all)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(f"{index_to_label[color_idx]} value", fontsize=17)
        cbar.ax.tick_params(labelsize=14)
        score = interaction_matrix[idx, color_idx]
        ax.set_title(f"Anchored ICE: {feat}  ←→  {index_to_label[color_idx]}"
                     f"  (interaction={score:.2f})", fontsize=17)
        ax.set_xlabel(f"{feat} (real scale)", fontsize=17)
        ax.tick_params(labelsize=14)
        ax.set_ylabel(f"Δ {cfg['label']} (anchored)", fontsize=16)
        ax.legend(fontsize=15)

    # 6th slot: pairwise interaction heatmap (justifies the curve colour-coding)
    axH = axes[-1]
    axH.set_visible(True)
    imH = axH.imshow(interaction_matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    axH.set_xticks(range(N_feat)); axH.set_xticklabels(feat_names, fontsize=15)
    axH.set_yticks(range(N_feat)); axH.set_yticklabels(feat_names, fontsize=15)
    axH.set_xlabel("Colored by →", fontsize=16)
    axH.set_ylabel("Feature →", fontsize=16)
    cbH = fig.colorbar(imH, ax=axH, pad=0.02)
    cbH.set_label("|ICE-range correlation|", fontsize=16)
    cbH.ax.tick_params(labelsize=14)
    for i in range(N_feat):
        for j in range(N_feat):
            val = interaction_matrix[i, j]
            axH.text(j, i, f"{val:.2f}", ha="center", va="center",
                     fontsize=13, color="black" if val < 0.5 else "white")
    axH.set_title("Pairwise Interaction Strength", fontsize=17)

    plt.suptitle(f"Anchored ICE — Interaction View — {cfg['label']}",
                 fontsize=21, y=1.01)
    plt.tight_layout()
    plt.savefig(f"Anchored_ICE_{cfg['col']}.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    print(f"\nFigures saved: Parity, SHAP_summary, SHAP_bar, PDP_ICE_plain, "
          f"Interaction_heatmap, Anchored_ICE  [{cfg['col']}]")

# ============================================================
# COMBINED PARITY FIGURE — both targets side by side (for paper)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
colors = {"SEA": "#4472C4", "Epsilon": "#ED7D31"}
for ax, cfg in zip(axes, TARGETS):
    d = parity_store[cfg["col"]]
    plot_parity(ax, d["y_true"], d["y_pred"],
                d["label"], d["unit"],
                d["r2"], d["rmse"], d["mae"],
                colors[cfg["col"]])
plt.suptitle("LOO-CV Parity — GPR$_{SEA}$ and GPR$_{\\varepsilon_M}$",
             fontsize=17, y=1.02)
plt.tight_layout()
plt.savefig("Parity_combined.pdf", dpi=300, bbox_inches="tight")
plt.show()
print("\nSaved: Parity_combined.pdf")

print("\nAll done.")
