"""
train.py — three neural networks that predict daylight, differing ONLY in the loss.

  black_box     : learns from example simulations only          (data loss)
  physics_only  : never sees a simulation; penalised for breaking
                  the light-balance rule on random designs       (physics loss)
  physics_data  : both                                            (data + physics)

Same network size, same optimiser, same number of steps for all three.

All networks predict "light arriving" (irradiance H).  The black box predicts
it for the 60 floor patches only — that *is* the daylight factor.  The
physics-informed networks predict it for *every* patch (180 values) so the
balance rule can be checked.  Light leaving a patch follows from the known
material rule  B = e + rho * H  (window glows, walls reflect), and the rule
that must hold is

        H = F B = F (e + rho * H)        <- residual = 0 for the true answer

Predicting H rather than B is deliberate: H varies smoothly along a wall even
across the window edge, while B jumps there.  Hard-wiring the material rule
means the network only has to learn the smooth part — a typical PIML trick:
bake in what you know, learn what you don't.

Run:  python train.py            (sweep over training-set size, ~minutes on CPU)
"""
from __future__ import annotations

import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

import physics as P

jax.config.update("jax_enable_x64", False)

# ----------------------------------------------------------------------------
# Physics in JAX (same formulas as physics.py, differentiable & jit-able)
# ----------------------------------------------------------------------------
F_T = jnp.asarray(P.ROOM["F"].T, dtype=jnp.float32)
FACE = jnp.asarray(P.ROOM["face"])
Y_HI = jnp.asarray(np.maximum(P.ROOM["a"][:, 1], P.ROOM["b"][:, 1]), dtype=jnp.float32)
Y_LO = jnp.asarray(np.minimum(P.ROOM["a"][:, 1], P.ROOM["b"][:, 1]), dtype=jnp.float32)
FLOOR = jnp.asarray(P.FLOOR)
X_LO, X_HI = jnp.asarray(P.X_LO, jnp.float32), jnp.asarray(P.X_HI, jnp.float32)


def materials_jax(x):
    sill, head, rf, rw, rc = [x[:, k:k + 1] for k in range(5)]
    cover = jnp.clip(jnp.minimum(head, Y_HI) - jnp.maximum(sill, Y_LO), 0.0, P.DX) / P.DX
    cover = jnp.where(FACE == 3, cover, 0.0)
    rho = jnp.where(FACE == 0, rf, 0.0) + jnp.where(FACE == 1, rw, 0.0) \
        + jnp.where(FACE == 2, rc, 0.0) + jnp.where(FACE == 3, (1 - cover) * rw, 0.0)
    return cover, rho


def irradiance(B):
    return B @ F_T                       # H_i = sum_j F_ij B_j


def balance_residual(x, Hh):
    """Light-balance residual for a predicted irradiance field Hh (M, N)."""
    e, rho = materials_jax(x)
    B = e + rho * Hh                     # material rule: glow + reflect
    return Hh - irradiance(B)            # arriving must equal what others send


def norm_x(x):
    return 2 * (x - X_LO) / (X_HI - X_LO) - 1


# ----------------------------------------------------------------------------
# Network: plain MLP, 5 inputs -> 3 x 128 hidden -> n_out
# ----------------------------------------------------------------------------
HIDDEN = [128, 128, 128]


def init_mlp(key, n_out):
    sizes = [5] + HIDDEN + [n_out]
    params = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        scale = (1.0 / m) ** 0.5 * (0.1 if i == len(sizes) - 2 else 1.0)
        params.append((scale * jax.random.normal(k, (m, n)), jnp.zeros(n)))
    return params


def mlp(params, x):
    h = norm_x(x)
    for W, b in params[:-1]:
        h = jax.nn.silu(h @ W + b)
    W, b = params[-1]
    return h @ W + b


def predict_df(kind, params, x):
    """Daylight factor on the floor (fraction), shape (M, 60)."""
    out = mlp(params, x)
    return out if kind == "black_box" else out[:, FLOOR]


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------
SCALE = 1e4   # work in (percentage points)^2 so the numbers are readable


def loss_fn(params, kind, w_data, w_phys, x_lab, y_lab, x_col):
    out_lab = mlp(params, x_lab)
    df_lab = out_lab if kind == "black_box" else out_lab[:, FLOOR]
    l_data = jnp.mean((df_lab - y_lab) ** 2) * SCALE
    if kind == "black_box":
        l_phys = 0.0
    else:
        l_phys = jnp.mean(balance_residual(x_col, mlp(params, x_col)) ** 2) * SCALE
    return w_data * l_data + w_phys * l_phys, (l_data, l_phys)


KINDS = {              # kind : (w_data, w_phys, n_out)
    "black_box":    (1.0, 0.0, len(P.FLOOR)),
    "physics_only": (0.0, 1.0, P.N),
    "physics_data": (1.0, 1.0, P.N),
}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def sample_collocation(key, n):
    """Random designs from the *whole* design range — no simulation needed."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    r = P.RANGES["all"]
    sill = jax.random.uniform(k1, (n,), minval=r["sill"][0], maxval=r["sill"][1])
    head = jax.random.uniform(k2, (n,), minval=sill + P.MIN_WIN_H, maxval=r["head"][1])
    u = lambda k, lo_hi: jax.random.uniform(k, (n,), minval=lo_hi[0], maxval=lo_hi[1])
    rf, rw, rc = u(k3, P.RHO_RANGES["floor"]), u(k4, P.RHO_RANGES["wall"]), u(k5, P.RHO_RANGES["ceiling"])
    return jnp.stack([sill, head, rf, rw, rc], 1)


def train_model(kind, x_lab, y_lab, steps=4000, seed=0, lr=2e-3, batch_lab=128,
                batch_col=256, w_phys=None, verbose=False):
    w_data, w_phys_default, n_out = KINDS[kind]
    w_phys = w_phys_default if w_phys is None else w_phys
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    params = init_mlp(k0, n_out)

    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.02)
    opt = optax.adam(sched)
    state = opt.init(params)

    x_lab = jnp.asarray(x_lab, jnp.float32)
    y_lab = jnp.asarray(y_lab, jnp.float32)
    n_lab = x_lab.shape[0]
    use_minibatch = n_lab > batch_lab

    @jax.jit
    def step(params, state, key):
        k1, k2 = jax.random.split(key)
        if use_minibatch:
            idx = jax.random.choice(k1, n_lab, (batch_lab,), replace=False)
            xl, yl = x_lab[idx], y_lab[idx]
        else:
            xl, yl = x_lab, y_lab
        xc = sample_collocation(k2, batch_col)
        (loss, parts), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params, kind, w_data, w_phys, xl, yl, xc)
        updates, state = opt.update(grads, state, params)
        params = optax.apply_updates(params, updates)
        return params, state, loss, parts

    hist = []
    t0 = time.perf_counter()
    for i in range(steps):
        key, k = jax.random.split(key)
        params, state, loss, (ld, lp) = step(params, state, k)
        if i % 500 == 0 or i == steps - 1:
            hist.append((i, float(loss), float(ld), float(lp)))
            if verbose:
                print(f"  {kind:13s} step {i:5d}  loss {float(loss):.4f}  data {float(ld):.4f}  phys {float(lp):.4f}")
    return params, dict(history=hist, train_time=time.perf_counter() - t0)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate(kind, params, x, df_true):
    df_pred = np.asarray(predict_df(kind, params, jnp.asarray(x, jnp.float32)))
    err = 100 * (df_pred - df_true)                   # percentage points
    out = dict(rmse_pp=float(np.sqrt(np.mean(err ** 2))),
               rel_rmse=float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean((100 * df_true) ** 2))),
               max_abs_pp=float(np.abs(err).max()))
    if kind != "black_box":
        Hh = mlp(params, jnp.asarray(x, jnp.float32))
        r = np.asarray(balance_residual(jnp.asarray(x, jnp.float32), Hh))
        out["balance_violation_pp"] = float(100 * np.sqrt(np.mean(r ** 2)))
    return out, df_pred


def params_to_numpy(params):
    return [(np.asarray(W), np.asarray(b)) for W, b in params]


# ----------------------------------------------------------------------------
# The experiment
# ----------------------------------------------------------------------------
def main(steps=4000, sizes=(10, 30, 100, 300, 1000), seeds=(0, 1, 2), out="results"):
    print("generating datasets with the exact solver ...")
    x_pool = P.sample_designs(max(sizes), "train", seed=1)
    _, y_pool = P.solve(x_pool)
    x_test = P.sample_designs(1000, "train", seed=2);  _, y_test = P.solve(x_test)
    x_extra = P.sample_designs(500, "extra", seed=3);  _, y_extra = P.solve(x_extra)
    np.savez(f"{out}_data.npz", x_pool=x_pool, y_pool=y_pool, x_test=x_test, y_test=y_test,
             x_extra=x_extra, y_extra=y_extra)

    results = []
    saved = {}
    for seed in seeds:
        # physics-only does not use labels -> train once per seed
        print(f"\n[seed {seed}] physics_only (0 simulations)")
        params, info = train_model("physics_only", x_pool[:1], y_pool[:1], steps, seed, verbose=True)
        m_in, _ = evaluate("physics_only", params, x_test, y_test)
        m_ex, _ = evaluate("physics_only", params, x_extra, y_extra)
        print(f"   test RMSE {m_in['rmse_pp']:.3f} pp   bigger-window RMSE {m_ex['rmse_pp']:.3f} pp   ({info['train_time']:.0f} s)")
        for n in sizes:
            results.append(dict(kind="physics_only", n_train=n, seed=seed, test=m_in, extra=m_ex,
                                train_time=info["train_time"]))
        saved[f"physics_only_s{seed}"] = params_to_numpy(params)

        for n in sizes:
            for kind in ("black_box", "physics_data"):
                print(f"\n[seed {seed}] {kind} with {n} simulations")
                params, info = train_model(kind, x_pool[:n], y_pool[:n], steps, seed, verbose=True)
                m_in, _ = evaluate(kind, params, x_test, y_test)
                m_ex, _ = evaluate(kind, params, x_extra, y_extra)
                print(f"   test RMSE {m_in['rmse_pp']:.3f} pp   bigger-window RMSE {m_ex['rmse_pp']:.3f} pp   ({info['train_time']:.0f} s)")
                results.append(dict(kind=kind, n_train=n, seed=seed, test=m_in, extra=m_ex,
                                    train_time=info["train_time"], history=info["history"]))
                saved[f"{kind}_n{n}_s{seed}"] = params_to_numpy(params)

    with open(f"{out}.json", "w") as f:
        json.dump(results, f, indent=1)
    flat = {}
    for name, ps in saved.items():
        for i, (W, b) in enumerate(ps):
            flat[f"{name}__W{i}"] = W
            flat[f"{name}__b{i}"] = b
    np.savez(f"{out}_models.npz", **flat)
    print(f"\nsaved {out}.json, {out}_models.npz, {out}_data.npz")
    return results


def load_params(npz, name):
    i, ps = 0, []
    while f"{name}__W{i}" in npz:
        ps.append((jnp.asarray(npz[f"{name}__W{i}"]), jnp.asarray(npz[f"{name}__b{i}"])))
        i += 1
    return ps


if __name__ == "__main__":
    import sys
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    main(steps=steps)
