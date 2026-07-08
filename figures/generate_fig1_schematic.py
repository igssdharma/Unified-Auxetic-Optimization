#!/usr/bin/env python3
"""
Draft schematic for Paper IV Figure 1 (BEV battery protection system).
Clean, self-made line schematic — no rendered/stock/AI car.

(a) Side-pole impact: top-view of the vehicle floor showing the battery pack,
    the auxetic battery-protection system (BPS) on the struck side, and the
    rigid pole loading direction.
(b) Crossflow cooling: coolant path through the pack (cold in / hot out).

Run:  python3 generate_fig1_schematic.py   ->  fig1_schematic.png / .pdf
Edit the COLORS / labels below to taste; redraw to regenerate.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrow
import numpy as np

C_BODY = "#444444"
C_PACK = "#cfe8c5"
C_PACKED = "#3f7d35"
C_BPS = "#e69500"
C_POLE = "#8c6d4f"
C_HOT = "#d62728"
C_COLD = "#1f77b4"
FONT = "serif"


def car_topview(ax, x0, y0, L, W):
    """Stylized top-view car silhouette (your own line drawing, not a render)."""
    # body: rounded rectangle, lightly tapered nose
    body = FancyBboxPatch((x0, y0), L, W,
                          boxstyle="round,pad=0.0,rounding_size=0.9",
                          fill=False, lw=2.0, ec=C_BODY)
    ax.add_patch(body)
    # windshield / cabin hint
    ax.plot([x0 + 0.62 * L, x0 + 0.62 * L], [y0 + 0.12 * W, y0 + 0.88 * W],
            color=C_BODY, lw=1.2, ls=(0, (4, 3)))
    ax.plot([x0 + 0.30 * L, x0 + 0.30 * L], [y0 + 0.12 * W, y0 + 0.88 * W],
            color=C_BODY, lw=1.2, ls=(0, (4, 3)))
    # wheels (4)
    wl, ww = 0.10 * L, 0.07 * W
    for wx, wy in [(x0 + 0.20 * L, y0 - ww), (x0 + 0.78 * L, y0 - ww),
                   (x0 + 0.20 * L, y0 + W), (x0 + 0.78 * L, y0 + W)]:
        ax.add_patch(Rectangle((wx, wy), wl, ww, facecolor=C_BODY, edgecolor="none"))


def panel_a(ax):
    x0, y0, L, W = 0.6, 1.7, 9.0, 4.2
    car_topview(ax, x0, y0, L, W)

    # battery pack (centred on the floor)
    px, py, pL, pW = x0 + 0.32 * L, y0 + 0.36 * W, 0.40 * L, 0.40 * W
    ax.add_patch(Rectangle((px, py), pL, pW, facecolor=C_PACK,
                           edgecolor=C_PACKED, lw=1.6))
    ax.text(px + pL / 2, py + pW / 2, "Battery\npack", ha="center", va="center",
            fontsize=11, family=FONT, color=C_PACKED, weight="bold")

    # auxetic BPS strip on the struck (lower) side, between pack and sill
    bx, by, bL, bH = px, py - 0.62, pL, 0.42
    ax.add_patch(Rectangle((bx, by), bL, bH, facecolor=C_BPS, edgecolor="k",
                           lw=0.6, alpha=0.95))
    n = 9
    xs = np.linspace(bx, bx + bL, n)
    ys = by + bH * (0.5 + 0.30 * np.array([(-1) ** k for k in range(n)]))
    ax.plot(xs, ys, color="k", lw=0.9)
    # BPS label to the LEFT with a leader (keeps the bottom clear for the pole)
    ax.annotate("Auxetic BPS", xy=(bx + 0.15, by + bH / 2),
                xytext=(x0 + 0.45, by + bH / 2 + 0.9),
                ha="center", va="center", fontsize=10.5, family=FONT,
                color=C_BPS, weight="bold",
                arrowprops=dict(arrowstyle="-", color=C_BPS, lw=1.0))

    # rigid pole + impact direction (from below = side pole)
    pole_x = px + 0.5 * pL
    pole_cy = y0 - 0.95
    ax.add_patch(Circle((pole_x, pole_cy), 0.40, facecolor=C_POLE,
                        edgecolor="k", lw=0.8))
    ax.text(pole_x + 0.60, pole_cy, "Rigid pole", ha="left", va="center",
            fontsize=10.5, family=FONT)
    ax.add_patch(FancyArrow(pole_x, pole_cy + 0.50, 0, by - (pole_cy + 0.50) - 0.05,
                           width=0.05, head_width=0.26, head_length=0.20,
                           length_includes_head=True, color=C_HOT))
    ax.text(pole_x - 0.45, (pole_cy + by) / 2, "impact", ha="right", va="center",
            fontsize=10, family=FONT, color=C_HOT, style="italic")

    ax.set_title("(a)  Side-pole impact protection", fontsize=12,
                 family=FONT, loc="left")
    ax.set_xlim(-0.4, 10.4); ax.set_ylim(-1.8, 6.6)
    ax.set_aspect("equal"); ax.axis("off")


def panel_b(ax):
    # battery pack with crossflow cooling channels
    px, py, pL, pW = 1.2, 1.2, 7.6, 4.0
    ax.add_patch(Rectangle((px, py), pL, pW, facecolor=C_PACK,
                           edgecolor=C_PACKED, lw=1.6))
    # cells as a light grid
    for gx in np.linspace(px, px + pL, 9)[1:-1]:
        ax.plot([gx, gx], [py, py + pW], color=C_PACKED, lw=0.6, alpha=0.4)
    # crossflow arrows: cold in (left), hot out (right), serpentine
    rows = np.linspace(py + 0.6, py + pW - 0.6, 3)
    for r in rows:
        ax.add_patch(FancyArrow(px - 0.9, r, 0.8, 0, width=0.04,
                     head_width=0.22, head_length=0.18,
                     length_includes_head=True, color=C_COLD))
        ax.annotate("", xy=(px + pL + 0.9, r), xytext=(px + pL + 0.1, r),
                    arrowprops=dict(arrowstyle="-|>", color=C_HOT, lw=2.0))
        ax.plot([px + 0.1, px + pL - 0.1], [r, r], color="0.5", lw=1.0,
                ls=(0, (5, 3)))
    ax.text(px - 1.0, py + pW + 0.25, "Coolant in", ha="left", va="bottom",
            fontsize=10.5, family=FONT, color=C_COLD, weight="bold")
    ax.text(px + pL + 1.0, py + pW + 0.25, "Coolant out", ha="right",
            va="bottom", fontsize=10.5, family=FONT, color=C_HOT, weight="bold")
    ax.text(px + pL / 2, py - 0.35, "Crossflow heat exchanger through the pack",
            ha="center", va="top", fontsize=10.5, family=FONT)

    ax.set_title("(b)  Thermal management", fontsize=12, family=FONT, loc="left")
    ax.set_xlim(-0.6, 10.0); ax.set_ylim(-0.8, 6.0)
    ax.set_aspect("equal"); ax.axis("off")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    panel_a(axes[0])
    panel_b(axes[1])
    plt.tight_layout(w_pad=2.0)
    fig.savefig("fig1_schematic.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig("fig1_schematic.pdf", bbox_inches="tight", facecolor="white")
    print("saved fig1_schematic.png / .pdf")


if __name__ == "__main__":
    main()
