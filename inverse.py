"""
inverse.py — answering a design question *backwards* with the surrogate.

Question an architect might ask:
    "I want at least 8 % daylight factor everywhere in the back 2 m of the room.
     What is the smallest window that does it, and where should it sit?"

Forward simulators can only answer "what does THIS window do?".  A neural
surrogate is differentiable, so we can run gradient descent on the design
itself: nudge sill and head heights downhill until the target is met with the
smallest window.  Here we use the physics-only network (trained on zero
simulations), then verify the answer with the exact solver and compare it with
a brute-force search over 7,000 exact simulations.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import physics as P
import train as T
from plots import BLUES, COLOR, INK, INK2, MUTED, SURFACE, WINDOW

TARGET = 0.08                 # 8 % daylight factor ...
BACK = P.FLOOR_X >= 4.0       # ... everywhere in the back 2 m
RHO = (0.2, 0.5, 0.8)         # floor, walls, ceiling (fixed for this question)


def design_from_z(z):
    """Unconstrained z -> (sill, head) inside the allowed box, window >= 0.5 m."""
    sill = 0.1 + 1.2 * jax.nn.sigmoid(z[0])
    head = sill + P.MIN_WIN_H + (2.9 - sill - P.MIN_WIN_H) * jax.nn.sigmoid(z[1])
    return sill, head


def solve_inverse(params, kind="physics_only", outer=8, inner=150, mu=2e4, verbose=True):
    """Minimise window height subject to  min DF(back 2 m) >= TARGET.

    Augmented-Lagrangian method: minimise  height + lam*c + (mu/2)*max(0, c + lam/mu)^2
    with c = TARGET - min DF, then update the multiplier lam <- max(0, lam + mu*c).
    This drives the constraint to be met *exactly* rather than approximately.
    """
    def constraint(z):
        sill, head = design_from_z(z)
        x = jnp.stack([sill, head, *RHO])[None]
        df = T.predict_df(kind, params, x)[0]
        return TARGET - jnp.min(df[BACK]), (sill, head, df)

    def objective(z, lam):
        c, (sill, head, df) = constraint(z)
        penalty = 0.5 * mu * jnp.clip(c + lam / mu, 0.0, None) ** 2 - lam ** 2 / (2 * mu)
        return (head - sill) + penalty, (sill, head, df, c)

    grad_fn = jax.jit(jax.value_and_grad(objective, has_aux=True))
    z = jnp.array([0.0, -2.0])                                  # start: mid sill, small window
    lam = 0.0
    grad_fn(z, lam)                                             # trigger JIT compile outside the timer
    opt = optax.adam(0.05)
    path = []
    t0 = time.perf_counter()
    for k in range(outer):
        state = opt.init(z)
        for i in range(inner):
            (val, (sill, head, df, c)), g = grad_fn(z, lam)
            path.append((float(sill), float(head)))
            upd, state = opt.update(g, state, z)
            z = optax.apply_updates(z, upd)
        c = float(constraint(z)[0])
        lam = max(0.0, lam + mu * c)
    dt = time.perf_counter() - t0
    sill, head = [float(v) for v in design_from_z(z)]
    if verbose:
        print(f"surrogate gradient descent: {outer*inner} steps in {dt*1e3:.0f} ms -> sill {sill:.3f} m, head {head:.3f} m, "
              f"window {head-sill:.3f} m")
    return sill, head, np.array(path), dt


def brute_force():
    sills = np.arange(0.1, 1.3 + 1e-9, 0.02)
    heads = np.arange(0.6, 2.9 + 1e-9, 0.02)
    S, Hd = np.meshgrid(sills, heads, indexing="ij")
    ok = Hd - S >= P.MIN_WIN_H
    X = np.stack([S.ravel(), Hd.ravel(), np.full(S.size, RHO[0]), np.full(S.size, RHO[1]), np.full(S.size, RHO[2])], 1)
    t0 = time.perf_counter()
    _, DF = P.solve(X)
    dt = time.perf_counter() - t0
    min_back = DF[:, BACK].min(1).reshape(S.shape)
    feasible = ok & (min_back >= TARGET)
    height = np.where(feasible, Hd - S, np.inf)
    i, j = np.unravel_index(np.argmin(height), height.shape)
    print(f"brute force on a 2 cm grid: {X.shape[0]} exact simulations in {dt:.1f} s -> sill {S[i,j]:.2f} m, "
          f"head {Hd[i,j]:.2f} m, window {Hd[i,j]-S[i,j]:.2f} m")
    return sills, heads, np.where(ok, min_back, np.nan), (S[i, j], Hd[i, j]), dt


def exact_optimum():
    """Reference answer: for each sill height, bisection on the exact solver for the lowest feasible head."""
    def min_back(s, h):
        _, DF = P.solve(np.array([s, h, *RHO]))
        return DF[0][BACK].min()
    best = None
    t0 = time.perf_counter()
    for s in np.arange(0.9, 1.3 + 1e-9, 0.01):
        lo, hi = s + P.MIN_WIN_H, 2.9
        if min_back(s, hi) < TARGET:
            continue
        for _ in range(30):
            m = 0.5 * (lo + hi)
            if min_back(s, m) >= TARGET:
                hi = m
            else:
                lo = m
        if best is None or hi - s < best[1] - best[0]:
            best = (s, hi)
    dt = time.perf_counter() - t0
    print(f"exact optimum by bisection on the simulator ({dt:.1f} s): sill {best[0]:.3f} m, head {best[1]:.3f} m, "
          f"window {best[1]-best[0]:.3f} m")
    return best


def main():
    models = np.load("results_models.npz")
    params = T.load_params(models, "physics_only_s0")

    sill, head, path, t_sur = solve_inverse(params)
    x_found = np.array([sill, head, *RHO])
    _, DF_exact = P.solve(x_found)
    df_pred = np.asarray(T.predict_df("physics_only", params, jnp.asarray(x_found[None], jnp.float32)))[0]
    print(f"check with exact solver: min DF in back 2 m = {100*DF_exact[0][BACK].min():.2f} %  (target {100*TARGET:.0f} %),"
          f"  surrogate said {100*df_pred[BACK].min():.2f} %")

    # sensitivities: how much does the back-of-room daylight change per metre of sill / head movement?
    def min_back(x):
        return T.predict_df("physics_only", params, x[None])[0][BACK].min()
    g = np.asarray(jax.grad(min_back)(jnp.asarray(x_found, jnp.float32)))
    print(f"sensitivity of back-of-room DF at the optimum: {100*g[0]:+.2f} pp per m of sill, {100*g[1]:+.2f} pp per m of head,"
          f" {100*g[2]:+.2f} pp per unit floor reflectance, {100*g[3]:+.2f} walls, {100*g[4]:+.2f} ceiling")

    sills, heads, min_back_map, (s_bf, h_bf), t_bf = brute_force()
    s_ex, h_ex = exact_optimum()
    print(f"surrogate answer is within {1e3*abs((head-sill)-(h_ex-s_ex)):.0f} mm of the exact optimum window height")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    pm = ax.pcolormesh(sills, heads, 100 * min_back_map.T, cmap=BLUES, shading="nearest", vmin=0, vmax=100 * np.nanmax(min_back_map))
    cs = ax.contour(sills, heads, 100 * min_back_map.T, levels=[100 * TARGET], colors=[INK], linewidths=1.6)
    ax.clabel(cs, fmt=lambda v: f"target {v:.0f} %", fontsize=8.5, colors=[INK])
    ax.plot(path[:, 0], path[:, 1], color=COLOR["physics_data"], lw=1.6, zorder=4)
    ax.plot(path[0, 0], path[0, 1], "o", color=COLOR["physics_data"], ms=7, markerfacecolor=SURFACE, markeredgewidth=1.6, zorder=5)
    ax.plot(sill, head, "*", color=COLOR["physics_data"], ms=15, zorder=6)
    ax.plot(s_ex, h_ex, "o", color=INK, ms=14, markerfacecolor="none", markeredgewidth=1.6, zorder=6)
    ax.text(path[0, 0] + 0.04, path[0, 1] + 0.02, "start", color=COLOR["physics_data"], fontsize=9, va="bottom")
    ax.text(1.28, 1.20, f"★  surrogate answer (gradient descent):\nsill {sill:.2f} m, head {head:.2f} m, window {head-sill:.3f} m",
            color=COLOR["physics_data"], fontsize=9, ha="right", va="top")
    ax.text(1.28, 0.90, f"○  exact optimum (bisection on the simulator):\nsill {s_ex:.2f} m, head {h_ex:.2f} m, window {h_ex-s_ex:.3f} m",
            color=INK, fontsize=9, ha="right", va="top")
    ax.set_xlabel("window sill height  [m]"); ax.set_ylabel("window head height  [m]")
    ax.set_title("Smallest window giving ≥ 8 % daylight factor in the back 2 m")
    ax.grid(False)
    cb = plt.colorbar(pm, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("lowest DF in back 2 m  [%]  (7,000 exact simulations)", color=INK2)
    cb.outline.set_visible(False); cb.ax.tick_params(color=MUTED, labelcolor=INK2)
    ax.set_xlim(sills[0], sills[-1]); ax.set_ylim(heads[0], heads[-1])

    ax = axes[1]
    x0 = np.array([*path[0], *RHO]); _, DF0 = P.solve(x0)
    ax.plot(P.FLOOR_X, 100 * DF0[0], color=MUTED, lw=1.6)
    ax.text(2.0, 5.3, f"starting guess ({x0[1]-x0[0]:.2f} m window)", color=MUTED, fontsize=9, va="center")
    ax.plot(P.FLOOR_X, 100 * df_pred, color=COLOR["physics_data"], lw=1.8, label="found design — surrogate prediction")
    ax.plot(P.FLOOR_X, 100 * DF_exact[0], color=INK, lw=1.4, ls=(0, (1, 2)), label="found design — exact check")
    ax.axhline(100 * TARGET, xmin=4 / 6, color=INK, lw=1)
    ax.axvspan(4, 6, color=INK, alpha=0.05, lw=0)
    ax.text(5, 100 * TARGET + 0.3, "target ≥ 8 % here", ha="center", color=INK, fontsize=9)
    ax.set_xlim(0, P.W); ax.set_ylim(0, None)
    ax.set_xlabel("depth from window wall  [m]"); ax.set_ylabel("daylight factor on floor  [%]")
    ax.set_title(f"Result: {head-sill:.2f} m window with its head at {head:.2f} m")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig("fig4_inverse_design.png", dpi=160)
    print("wrote fig4_inverse_design.png")


if __name__ == "__main__":
    main()
