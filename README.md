# Daylight PIML experiment — does telling a neural network the physics help?

A small, fully self-contained test of physics-informed machine learning (PIML)
on a daylighting problem.  Everything runs on a laptop CPU in ~15 minutes.

## The problem

A 2-D section of a room, 6 m deep × 3 m tall, one window in the left wall,
overcast sky, window modelled as frosted (diffusing) glass.  Five design
variables: window sill height, window head height, reflectance of floor,
walls and ceiling.  The quantity to predict: the **daylight factor along the
floor** (60 points).

## The physics

Matte surfaces obey one balance rule (the diffuse rendering equation / radiosity):

    light arriving at patch i  =  Σ_j  F_ij · (glow_j + reflectance_j · light arriving at patch j)

`F_ij` (form factors) say what fraction of light leaving patch j lands on patch i;
in 2-D they are exact (Hottel's crossed strings).  `physics.py` solves this
system exactly (180 patches, 0.6 ms) and is the ground truth.

## The three networks (identical MLPs, 5 → 128 → 128 → 128 → out)

| model          | trained on                                       | loss                     |
|----------------|--------------------------------------------------|--------------------------|
| black box      | example simulations only                         | data error               |
| physics only   | **no simulations** — random designs, unlabelled  | balance-rule residual    |
| physics + data | both                                             | data error + residual    |

The physics-informed networks predict *light arriving* at every patch; the
known material rule (glow + reflect) is hard-wired.  Predicting the smooth
quantity and baking in the jump at the window edge is what made the physics
loss trainable (first attempt, predicting light *leaving*, got stuck).

## Files

| file                      | what                                                          |
|---------------------------|---------------------------------------------------------------|
| `physics.py`              | room, form factors, exact solver, random designs, self-checks |
| `train.py`                | networks, losses, training sweep (writes `results*.json/npz`) |
| `plots.py`                | figures 1–3                                                   |
| `inverse.py`              | inverse design: smallest window for ≥ 8 % DF in the back 2 m  |
| `fig1_setup.png`          | the room and what is being predicted                          |
| `fig2_error_vs_data.png`  | main result: error vs number of simulations                   |
| `fig3_examples.png`       | predictions on typical unseen rooms (30 simulations)          |
| `fig4_inverse_design.png` | gradient-descent design through the surrogate                 |

## Run

    pip install numpy matplotlib "jax[cpu]" optax
    python physics.py      # self-checks of the solver
    python train.py        # sweep: 3 models × 5 data sizes × 3 seeds, ~10 min on 2 cores
    python plots.py
    python inverse.py

## Results (RMSE on daylight factor, percentage points; typical DF is ~11 % in-range, ~26 % for the bigger windows)

| simulations | black box in-range / bigger windows | physics + data | physics only |
|------------:|------------------------------------:|---------------:|-------------:|
|          10 | 3.95 / 6.05                         | 0.071 / 0.118  | 0.045 / 0.085 |
|          30 | 0.44 / 2.14                         | 0.058 / 0.126  | 0.045 / 0.085 |
|         100 | 0.080 / 1.52                        | 0.042 / 0.126  | 0.045 / 0.085 |
|         300 | 0.045 / 1.26                        | 0.036 / 0.124  | 0.045 / 0.085 |
|        1000 | 0.034 / 1.27                        | 0.031 / 0.124  | 0.045 / 0.085 |

Caveats: 2-D toy (daylight factors are higher than in a real 3-D room), diffuse
light only, fixed room geometry, and the "slow simulator" here is instant, so
no speed-up is claimed — the experiment is about *how the training behaves*.
