"""
physics.py — an exact, tiny daylight solver for a 2-D room section.

Why 2-D?  It is a "wind-tunnel model" of daylighting: the classic section
drawing of a room with a window, watching the daylight factor fall off from
the window towards the back of the room.  The physics has the same structure
as the full 3-D problem that Radiance solves, only the geometry is simpler.

Physics (diffuse radiosity — the rendering equation for matte surfaces):

    light leaving patch i  =  own emission  +  reflectance_i * light arriving
    B_i                    =  e_i           +  rho_i * sum_j F_ij B_j

  B     radiosity (light leaving per unit area)          [N]
  e     emission: 1 on window patches, 0 elsewhere       [N]
  rho   reflectance (0 on window patches)                [N]
  F_ij  form factor: fraction of light leaving i that lands on j   [N, N]

The window is modelled as frosted (diffusing) glass glowing evenly under an
overcast sky, with radiosity 1.  With that normalisation the irradiance on a
floor patch, H = (F B)_floor, *is* the daylight factor (fraction of the
unobstructed outdoor horizontal illuminance).

Form factors in 2-D are exact via Hottel's crossed-strings rule, so the
ground truth here is exact up to the patch size (no Monte-Carlo noise).
"""
from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
W = 6.0      # room depth, window wall at x = 0, back wall at x = W   [m]
H = 3.0      # room height, floor y = 0, ceiling y = H                [m]
DX = 0.1     # patch size                                             [m]

# Design-variable ranges  (sill, head, rho_floor, rho_wall, rho_ceiling)
# "train" = ordinary windows.  "extra" = floor-to-ceiling glazing the network
# never sees labelled examples of.  "all" = the union, where the physics rule
# can be checked for free (no simulation needed).
MIN_WIN_H = 0.5
RANGES = {
    "train": dict(sill=(0.5, 1.3), head=(None, 2.2)),
    "extra": dict(sill=(0.1, 0.5), head=(2.2, 2.9)),
    "all":   dict(sill=(0.1, 1.3), head=(None, 2.9)),
}
RHO_RANGES = dict(floor=(0.1, 0.4), wall=(0.3, 0.8), ceiling=(0.5, 0.9))

# Bounds used to normalise network inputs to [-1, 1]
X_LO = np.array([0.1, 0.6, 0.1, 0.3, 0.5])
X_HI = np.array([1.3, 2.9, 0.4, 0.8, 0.9])


def make_room():
    """Boundary of the room walked counter-clockwise, cut into patches.

    Returns dict with
      a, b   : (N,2) start / end point of each patch
      L      : (N,)  patch length
      face   : (N,)  0 floor, 1 right (back) wall, 2 ceiling, 3 left (window) wall
      F      : (N,N) form factors
    """
    nx, ny = int(round(W / DX)), int(round(H / DX))
    xs, ys = np.linspace(0, W, nx + 1), np.linspace(0, H, ny + 1)

    def seg(xa, ya, xb, yb):
        return np.stack([xa, ya], 1), np.stack([xb, yb], 1)

    a_f, b_f = seg(xs[:-1], 0 * xs[:-1], xs[1:], 0 * xs[1:])                   # floor  ->
    a_r, b_r = seg(W + 0 * ys[:-1], ys[:-1], W + 0 * ys[1:], ys[1:])           # back wall ^
    a_c, b_c = seg(xs[::-1][:-1], H + 0 * xs[:-1], xs[::-1][1:], H + 0 * xs[1:])  # ceiling <-
    a_l, b_l = seg(0 * ys[:-1], ys[::-1][:-1], 0 * ys[1:], ys[::-1][1:])       # window wall v

    a = np.concatenate([a_f, a_r, a_c, a_l])
    b = np.concatenate([b_f, b_r, b_c, b_l])
    face = np.concatenate([np.full(nx, 0), np.full(ny, 1), np.full(nx, 2), np.full(ny, 3)])
    L = np.linalg.norm(b - a, axis=1)

    # Hottel's crossed strings:  F_ij = (crossed - uncrossed) / (2 L_i)
    d = lambda p, q: np.linalg.norm(p[:, None, :] - q[None, :, :], axis=-1)
    crossed = d(a, a) + d(b, b)
    uncrossed = d(a, b) + d(b, a)
    F = np.clip(crossed - uncrossed, 0.0, None) / (2 * L[:, None])
    np.fill_diagonal(F, 0.0)

    return dict(a=a, b=b, L=L, face=face, F=F, nx=nx, ny=ny)


ROOM = make_room()
N = len(ROOM["L"])
FLOOR = np.where(ROOM["face"] == 0)[0]          # indices of floor patches
FLOOR_X = 0.5 * (ROOM["a"][FLOOR, 0] + ROOM["b"][FLOOR, 0])   # their centres [m]


# ----------------------------------------------------------------------------
# Materials from design variables
# ----------------------------------------------------------------------------
def materials(x):
    """x = (sill, head, rho_floor, rho_wall, rho_ceiling), shape (5,) or (M,5).

    Returns e (emission) and rho (reflectance) per patch, shapes (...,N).
    A window-wall patch partly covered by the window gets fractional
    emission c and reflectance (1-c)*rho_wall, so everything is smooth in
    sill/head (no snapping to the patch grid).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    sill, head, rf, rw, rc = [x[:, k][:, None] for k in range(5)]
    face = ROOM["face"][None, :]
    y_hi = np.maximum(ROOM["a"][:, 1], ROOM["b"][:, 1])[None, :]
    y_lo = np.minimum(ROOM["a"][:, 1], ROOM["b"][:, 1])[None, :]
    cover = np.clip(np.minimum(head, y_hi) - np.maximum(sill, y_lo), 0.0, DX) / DX
    cover = np.where(face == 3, cover, 0.0)
    e = cover
    rho = np.where(face == 0, rf, 0.0) + np.where(face == 1, rw, 0.0) \
        + np.where(face == 2, rc, 0.0) + np.where(face == 3, (1 - cover) * rw, 0.0)
    return e, rho


# ----------------------------------------------------------------------------
# Exact solver
# ----------------------------------------------------------------------------
def solve(x):
    """Exact light balance.  Returns B (M,N) radiosity and DF (M,n_floor) daylight factor."""
    e, rho = materials(x)
    F = ROOM["F"]
    M = e.shape[0]
    A = np.eye(N)[None] - rho[:, :, None] * F[None]        # (M,N,N)
    B = np.linalg.solve(A, e[:, :, None])[:, :, 0]         # (M,N)
    Hirr = B @ F.T                                         # H_i = sum_j F_ij B_j
    return B, Hirr[:, FLOOR]


def residual(x, B):
    """Light-balance residual  B - e - rho*(F B)  — zero for the exact solution."""
    e, rho = materials(x)
    return B - e - rho * (B @ ROOM["F"].T)


# ----------------------------------------------------------------------------
# Random designs
# ----------------------------------------------------------------------------
def sample_designs(n, which="train", seed=0):
    """n random designs (sill, head, rho_floor, rho_wall, rho_ceiling) from a named range."""
    rng = np.random.default_rng(seed)
    r = RANGES[which]
    sill = rng.uniform(*r["sill"], n)
    head_lo = (sill + MIN_WIN_H) if r["head"][0] is None else np.maximum(sill + MIN_WIN_H, r["head"][0])
    head = rng.uniform(head_lo, r["head"][1])
    rf = rng.uniform(*RHO_RANGES["floor"], n)
    rw = rng.uniform(*RHO_RANGES["wall"], n)
    rc = rng.uniform(*RHO_RANGES["ceiling"], n)
    return np.stack([sill, head, rf, rw, rc], 1)


def normalize(x):
    return 2 * (np.asarray(x) - X_LO) / (X_HI - X_LO) - 1


# ----------------------------------------------------------------------------
# Self-checks
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    F, L = ROOM["F"], ROOM["L"]
    print(f"patches: {N}  (floor {ROOM['nx']}, back wall {ROOM['ny']}, ceiling {ROOM['nx']}, window wall {ROOM['ny']})")
    rows = F.sum(1)
    print(f"row sums of F (should be 1):  min {rows.min():.6f}  max {rows.max():.6f}")
    recip = np.abs(L[:, None] * F - (L[:, None] * F).T).max()
    print(f"reciprocity L_i F_ij = L_j F_ji, max violation: {recip:.2e}")
    print(f"F >= 0: {bool((F >= 0).all())}")

    # a sample room
    x = np.array([0.9, 2.0, 0.2, 0.5, 0.8])
    t = time.perf_counter(); B, DF = solve(x); dt = time.perf_counter() - t
    print(f"\nexample design sill=0.9 head=2.0 rho=(0.2,0.5,0.8):  solve time {dt*1e3:.2f} ms")
    print("daylight factor along floor (%), every metre:",
          np.round(100 * DF[0][::10], 2), "... back:", round(100 * DF[0][-1], 2))
    print(f"max |residual| of exact solution: {np.abs(residual(x, B)).max():.2e}")

    # energy conservation: light in through the window = light absorbed everywhere
    e, rho = materials(x)
    Hirr = B @ F.T
    light_in = (e * L).sum()
    absorbed = ((1 - rho) * Hirr * L).sum()
    print(f"energy balance: in {light_in:.6f}  absorbed {absorbed:.6f}  rel. error {abs(light_in-absorbed)/light_in:.2e}")

    # does the daylight factor fall off with depth?
    print("DF monotonically decreasing beyond 1 m from window:",
          bool(np.all(np.diff(DF[0][10:]) <= 1e-12)))

    # bigger window -> more light everywhere
    _, DF_big = solve(np.array([0.5, 2.5, 0.2, 0.5, 0.8]))
    print("bigger window gives more light at every floor point:", bool(np.all(DF_big > DF)))

    # batch timing (this is the "slow simulator" we are replacing)
    xs = sample_designs(1000, "train", seed=1)
    t = time.perf_counter(); solve(xs); dt = time.perf_counter() - t
    print(f"\n1000 exact solves: {dt:.2f} s  ({dt:.1f} ms each)")
