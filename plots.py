"""
plots.py — figures for the daylight PIML experiment.

Reads results.json / results_models.npz / results_data.npz written by train.py.
Writes fig1_setup.png, fig2_error_vs_data.png, fig3_examples.png.
"""
from __future__ import annotations

import json

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

import physics as P
import train as T

# ---- palette (validated reference palette, light mode) ----------------------
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"black_box": "#2a78d6", "physics_data": "#eb6834", "physics_only": "#1baf7a"}
MARK = {"black_box": "o", "physics_data": "s", "physics_only": "^"}
LABEL = {"black_box": "black box (data only)", "physics_data": "physics + data",
         "physics_only": "physics only (0 simulations)"}
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("blues", SEQ)
WINDOW = "#eb6834"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 9,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "medium",
    "axes.titlelocation": "left",
})


def load():
    res = json.load(open("results.json"))
    models = np.load("results_models.npz")
    data = np.load("results_data.npz")
    return res, models, data


def draw_room(ax, x, title):
    """Section of the room with every patch coloured by light arriving (irradiance)."""
    B, DF = P.solve(x)
    Hirr = (B @ P.ROOM["F"].T)[0]
    a, b, face = P.ROOM["a"], P.ROOM["b"], P.ROOM["face"]
    segs = np.stack([a, b], 1)
    lc = LineCollection(segs, cmap=BLUES, linewidths=7, capstyle="butt")
    lc.set_array(100 * Hirr)
    lc.set_clim(0, 100 * Hirr.max())
    ax.add_collection(lc)
    # window
    e, _ = P.materials(x)
    w = np.where(e[0] > 0.5)[0]
    ax.plot([0, 0], [x[0], x[1]], color=WINDOW, lw=9, solid_capstyle="butt", zorder=3)
    ax.text(-0.18, 0.5 * (x[0] + x[1]), "window", color=WINDOW, rotation=90, ha="right", va="center", fontsize=9)
    ax.set_xlim(-0.6, P.W + 0.3)
    ax.set_ylim(-0.45, P.H + 0.35)
    ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0, 2, 4, 6]); ax.set_yticks([0, 3])
    ax.set_xlabel("depth from window wall  [m]")
    ax.set_title(title)
    cb = plt.colorbar(lc, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("light arriving on surface  [% of outdoor]", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=MUTED, labelcolor=INK2)
    ax.text(0.5 * P.W, -0.3, "floor: daylight factor read here", ha="center", va="top", color=INK2, fontsize=9)
    return DF[0]


def fig_setup():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    x_mid = np.array([0.9, 2.0, 0.2, 0.5, 0.8])
    draw_room(axes[0], x_mid, "The room section the networks learn  (sill 0.9 m, head 2.0 m)")

    ax = axes[1]
    designs = [([1.2, 1.7, 0.2, 0.5, 0.8], "small window  0.5 m"),
               ([0.9, 2.0, 0.2, 0.5, 0.8], "medium window  1.1 m"),
               ([0.2, 2.9, 0.2, 0.5, 0.8], "floor-to-ceiling  2.7 m")]
    shades = [SEQ[3], SEQ[7], SEQ[11]]
    for (x, name), c in zip(designs, shades):
        _, DF = P.solve(np.array(x))
        y = 100 * DF[0]
        ax.plot(P.FLOOR_X, y, color=c, lw=2)
        ax.text(P.W + 0.08, y[-1], name, color=c, va="center", fontsize=9)
    ax.set_xlim(0, P.W + 2.2)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax.set_xlabel("depth from window wall  [m]")
    ax.set_ylabel("daylight factor on floor  [%]")
    ax.set_title("What the networks predict: daylight factor along the floor")
    ax.text(0.98, 0.97, "same reflectances for all three:\nfloor 0.2, walls 0.5, ceiling 0.8",
            transform=ax.transAxes, va="top", ha="right", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig("fig1_setup.png", dpi=160)
    plt.close(fig)


def fig_error_vs_data(res):
    sizes = sorted({r["n_train"] for r in res})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, split, title in [(axes[0], "test", "Unseen rooms, same kind of windows as training"),
                             (axes[1], "extra", "Bigger windows than any seen in training (extrapolation)")]:
        for kind in ("black_box", "physics_data", "physics_only"):
            mean, lo, hi = [], [], []
            for n in sizes:
                v = [r[split]["rmse_pp"] for r in res if r["kind"] == kind and r["n_train"] == n]
                mean.append(np.mean(v)); lo.append(np.min(v)); hi.append(np.max(v))
            mean, lo, hi = map(np.array, (mean, lo, hi))
            c = COLOR[kind]
            if kind == "physics_only":
                ax.axhspan(lo.mean(), hi.mean(), color=c, alpha=0.15, lw=0)
                ax.axhline(mean.mean(), color=c, lw=2)
                ax.text(sizes[0], mean.mean() * 0.80, LABEL[kind], color=c, fontsize=9, va="top")
            else:
                ax.fill_between(sizes, lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(sizes, mean, color=c, lw=2, marker=MARK[kind], ms=6,
                        markerfacecolor=SURFACE, markeredgewidth=1.6)
                if split == "extra":   # direct labels only where they cannot collide; the legend covers the rest
                    ax.text(sizes[-1] * 1.12, mean[-1], LABEL[kind], color=c, fontsize=9, va="center")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
        yt = [0.03, 0.1, 0.3, 1, 3]
        ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt])
        ax.set_ylim(0.025, 8)
        ax.set_xlim(sizes[0] * 0.8, sizes[-1] * 6)
        ax.set_xlabel("number of example simulations used for training")
        ax.set_title(title)
        ax.grid(True, which="major"); ax.grid(False, which="minor")
    axes[0].set_ylabel("error on daylight factor  [RMSE, percentage points]")
    handles = [plt.Line2D([], [], color=COLOR[k], lw=2, marker=MARK[k] if k != "physics_only" else None,
                          markerfacecolor=SURFACE, label=LABEL[k]) for k in ("black_box", "physics_data", "physics_only")]
    axes[0].legend(handles=handles, loc="upper right")
    fig.text(0.01, 0.01, "lines: mean of 3 random seeds; bands: min–max.  Same network, same training steps; only the loss differs.",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig2_error_vs_data.png", dpi=160)
    plt.close(fig)


def fig_examples(models, data, n_show=30, seed=0):
    """Predictions of all three models trained with n_show simulations, on typical rooms."""
    params = {k: T.load_params(models, f"{k}_n{n_show}_s{seed}" if k != "physics_only" else f"physics_only_s{seed}")
              for k in COLOR}
    panels = []
    for split, name in [("test", "unseen room, ordinary window"), ("extra", "unseen room, floor-to-ceiling window")]:
        x, y = data[f"x_{split}"], data[f"y_{split}"]
        preds = {k: np.asarray(T.predict_df(k, params[k], jnp.asarray(x, jnp.float32))) for k in COLOR}
        err_bb = np.sqrt(np.mean((100 * (preds["black_box"] - y)) ** 2, axis=1))
        # the room where the black box has its *median* error -> a typical case, not a cherry-picked one
        i = int(np.argsort(err_bb)[len(err_bb) // 2])
        panels.append((name, x[i], y[i], {k: preds[k][i] for k in COLOR}))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, (name, x, y, pr) in zip(axes, panels):
        ax.plot(P.FLOOR_X, 100 * y, color=INK, lw=2.4, label="exact simulation", zorder=5)
        for k in ("black_box", "physics_data", "physics_only"):
            ax.plot(P.FLOOR_X, 100 * pr[k], color=COLOR[k], lw=1.6, marker=MARK[k], ms=4, markevery=4,
                    markerfacecolor=SURFACE, markeredgewidth=1.2, label=LABEL[k])
        ax.set_title(f"{name}\nsill {x[0]:.2f} m, head {x[1]:.2f} m, reflectances {x[2]:.2f} / {x[3]:.2f} / {x[4]:.2f}")
        ax.set_xlabel("depth from window wall  [m]")
        ax.set_xlim(0, P.W)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("daylight factor on floor  [%]")
    axes[0].legend(loc="upper right")
    fig.text(0.01, 0.01, f"black box and physics+data trained on {n_show} simulations; physics-only on none.  "
             "Rooms shown are the black box's median-error case in each test set (typical, not worst).",
             color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("fig3_examples.png", dpi=160)
    plt.close(fig)


def summary_table(res):
    sizes = sorted({r["n_train"] for r in res})
    print(f"{'simulations':>12} | {'black box':>22} | {'physics + data':>22} | {'physics only':>22}")
    print(f"{'':>12} | {'in-range   bigger-win':>22} | {'in-range   bigger-win':>22} | {'in-range   bigger-win':>22}")
    for n in sizes:
        cells = []
        for kind in ("black_box", "physics_data", "physics_only"):
            a = np.mean([r["test"]["rmse_pp"] for r in res if r["kind"] == kind and r["n_train"] == n])
            b = np.mean([r["extra"]["rmse_pp"] for r in res if r["kind"] == kind and r["n_train"] == n])
            cells.append(f"{a:8.3f}   {b:8.3f}")
        print(f"{n:>12} | " + " | ".join(f"{c:>22}" for c in cells))
    print("(RMSE in daylight-factor percentage points, mean of seeds)")


if __name__ == "__main__":
    res, models, data = load()
    fig_setup()
    fig_error_vs_data(res)
    fig_examples(models, data)
    summary_table(res)
    print("wrote fig1_setup.png fig2_error_vs_data.png fig3_examples.png")
