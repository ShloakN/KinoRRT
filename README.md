# KinoRRT: Kinodynamic RRT* for Car-Like Vehicles

A fast **kinodynamic RRT\*** path planner for car-like (Ackermann) vehicles, written in Python.
It plans **dynamically feasible** trajectories on a drivable-area cost map with obstacles. It does this by
combining an **offline motion-primitive library** with an **LQR steering function**, and uses
**Numba JIT** to speed up the hot loops.

<p align="center">
  <img src="docs/images/curved_map.png" width="48%" alt="Planning on the curved road map"/>
  <img src="docs/images/straight_map_run3.png" width="48%" alt="Planning on the straight road map"/>
</p>

<p align="center">
  <img src="docs/images/closed_loop.gif" width="60%" alt="Closed-loop receding-horizon planning"/>
  <br/><em>Closed-loop receding-horizon planning: the planner is re-run from the vehicle's current state every step.</em>
</p>

---

## Features

- **Kinodynamic RRT\***: tree search over the full vehicle state `[x, y, yaw, v]`, with near-node
  re-parenting and rewiring to improve path cost.
- **Offline motion library**: precomputed, constraint-checked maneuvers are looked up with a KD-tree
  and transformed to the node's pose. This is much cheaper than integrating dynamics online.
- **LQR fallback steering**: when no primitive fits well, a velocity-scheduled LQR controller steers
  toward the sample. It is also used for rewiring. Riccati solutions are cached
  (`functools.lru_cache`) on rounded velocity, and the gain is solved once in the body frame and then rotated.
- **Vehicle dynamic constraints**: speed limits, steering angle and steering rate, curvature and curvature rate,
  longitudinal and lateral acceleration, and the friction circle.
- **Drivable-area cost map**: the cost map penalizes leaving the road, and obstacles are burned into it.
  The planner uses it for cost-biased sampling and adds it to the trajectory cost.
- **Collision checking**: point-in-circle and segment-circle intersection tests against circular obstacles.
- **Numba-accelerated** dynamics integration, collision checks, primitive transforms and cost evaluation.
- **Receding-horizon demo**: a closed-loop simulation on a kinematic bicycle model.
- **CARLA support**: an optional generator builds a motion library from a CARLA vehicle
  (Dodge Charger 2020) instead of the analytic bicycle model.

## How it works

```
             ┌────────────────────────────────────────────────────────────┐
  sample ──► │ goal-biased / cost-map-biased state sample  x_rand         │
             └──────────────┬─────────────────────────────────────────────┘
                            ▼
             nearest node (weighted KD-tree on [x, y, yaw, v])
                            ▼
      ┌─────────────────────────────────────┐    poor match    ┌───────────────────────┐
      │ Motion library: query k=5 primitives │ ───────────────► │ LQR steer (cached     │
      │ by (v, relative yaw, v_target),      │                  │ Riccati, rotated gain)│
      │ transform, collision + cost check    │                  └──────────┬────────────┘
      └──────────────────┬──────────────────┘                             │
                         └──────────────────────┬──────────────────────────┘
                                                ▼
                        choose best parent among near nodes (LQR)  ──►  add node
                                                ▼
                        rewire near nodes through the new node (LQR)
                                                ▼
                                 goal within tolerance? ──► return path + controls
```

**State:** `[x, y, yaw, v]`  **Control:** `[acceleration, steering angle]`

**Edge cost:** `w_time · T + w_control · Σ‖u‖² + w_area · Σ costmap(traj)`

## Repository layout

```
KinoRRT/
├── kino_rrt_star.py            # Main planner (V3): KinoRRTStar, LQR steering, motion library, cost map
├── continuous_planning.py      # Closed-loop receding-horizon simulation using the planner
├── maps.py                     # Example drivable-area cost maps + circular obstacles (12 m x 12 m, 0.2 m cells)
├── motion_libraries/
│   ├── motion_library.pkl      # Default primitive library (small test vehicle, 642 primitives)
│   └── Dodge_Charger.pkl       # Library generated with Dodge Charger parameters
├── tools/
│   ├── generate_motion_library.py        # Build a motion library offline (kinematic bicycle model)
│   ├── generate_motion_library_carla.py  # Build a motion library from a CARLA vehicle
│   ├── costmap_generator.py              # Rasterize a polygon into a drivable-area cost map
│   └── export_motion_library_txt.py      # Dump a .pkl library to text for inspection
├── legacy/
│   ├── kino_rrt_star_v1.py     # V1: LQR-steered kinodynamic RRT*
│   └── kino_rrt_star_v2.py     # V2: online primitives + LQR, obstacles, batched KD-tree updates
└── docs/images/                # Figures used in this README
```

## Installation

```bash
git clone https://github.com/<your-username>/KinoRRT.git
cd KinoRRT
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** Numba supports only certain NumPy versions (currently up to 2.2), so `requirements.txt` pins NumPy to match.

## Usage

### Single-shot planning

```bash
python kino_rrt_star.py                       # curved road map
python kino_rrt_star.py --map straight        # straight road map
python kino_rrt_star.py --seed 4 --save outputs/curved.png --no-show   # reproduces the figure above
```

| Option | Default | Description |
|---|---|---|
| `--map {curved,straight}` | `curved` | Built-in map from `maps.py` |
| `--library PATH` | `motion_libraries/motion_library.pkl` | Motion-primitive library to use |
| `--max-iter N` | `1000` | Maximum RRT\* iterations |
| `--max-time S` | `0.3` | Planning time budget (seconds). If the goal is not reached in time, the closest path found is returned |
| `--goal-tol M` | `1.0` | Goal position tolerance (metres) |
| `--seed N` | none | Random seed for reproducible runs |
| `--save FILE` | none | Save the figure |
| `--no-show` | off | Don't open a plot window |

Each run plots the cost map (white is drivable, grey is off-road, black is an obstacle), the explored tree (cyan) and the final path (blue).

### Use it from Python

```python
import numpy as np
import maps
from kino_rrt_star import KinoRRTStar, VehicleDynamicConstraints, warmup_jit

start = np.array([0, 0, np.deg2rad(45), 0.0])   # x, y, yaw, v
goal  = np.array([10, 10, np.deg2rad(45), 5.0])
bounds = {'x': [0, 12], 'y': [0, 12]}

planner = KinoRRTStar(start, goal, bounds, VehicleDynamicConstraints(),
                      obstacles=maps.curved_map_obstacles,        # [(cx, cy, r), ...]
                      driveable_area=maps.curved_map.copy(),      # 2D cost grid, 0.2 m / cell
                      max_iter=1000, max_time=0.3, goal_tol=1.0)
warmup_jit()                       # compile Numba kernels once (optional, avoids first-call latency)
path, controls = planner.plan()    # path: (N, 4) states, controls: (N, 2) [accel, steer]
```

### Closed-loop (receding-horizon) simulation

```bash
python continuous_planning.py
python continuous_planning.py --headless --save-gif outputs/closed_loop.gif --seed 1
```

### Generate your own motion library

```bash
# Default library used by the planner (small test vehicle)
python tools/generate_motion_library.py --vehicle tr6 --velocities 20 --steers 21 --accels 15 \
       --output motion_libraries/my_library.pkl

# Dodge Charger parameters
python tools/generate_motion_library.py --vehicle charger

# Then plan with it
python kino_rrt_star.py --library motion_libraries/my_library.pkl
```

Each primitive is stored as `{'key': (steer, v_start, Δyaw, v_end), 'value': [accel, steer], 'trajectory': (N, 4)}`.
Denser grids give richer libraries but larger files. For example, a 325k-primitive library is about 200 MB, which is too
large for Git, so only the small libraries are included. The figure below was produced with a 325k-primitive library:

<p align="center"><img src="docs/images/straight_map_325k_library.png" width="55%" alt="Result with a 325k-primitive library"/></p>

To build a library from a real simulator vehicle, start CARLA and run `python tools/generate_motion_library_carla.py`
(requires the `carla` Python package).

### Make your own map

Cost maps are 2D arrays indexed `[row=y, col=x]` with the origin at the bottom-left. Cell size is 0.2 m by default.
Low values mean drivable, high values mean off-road, and obstacles are set to `1e6` internally.
`tools/costmap_generator.py` rasterizes a polygon (the road outline) into such a grid:

```python
from tools.costmap_generator import draw_polygon
road = draw_polygon(60, 60, [(8, 0), (25, 5), (35, 10), (45, 20), (53, 40), (45, 55), (37, 35), (30, 26), (3, 15)],
                    fill_value=10, init_value=1000)
```

## Vehicle parameters

The default planner constraints (`VehicleDynamicConstraints` in `kino_rrt_star.py`) describe a small autonomous test vehicle:

| Parameter | Value |
|---|---|
| Wheelbase | 1.3 m |
| Speed range | 0.5 – 8.34 m/s |
| Max steering angle / rate | 1.04 rad / 31.4 rad/s |
| Max curvature | 0.4347 1/m |
| Max longitudinal / lateral accel | 5.3 / 5.4 m/s² |
| Tire friction coefficient | 0.58 |

Change these, and regenerate the motion library with matching parameters, to plan for a different vehicle.

## Tuning knobs

The main knobs live in `KinoRRTStar.__init__`:

| Attribute | Default | Effect |
|---|---|---|
| `goal_bias` | 0.25 | Probability of sampling the goal directly |
| `weights_kd` | `[1, 1, 0.7, 0.2]` | State-distance weights for `[x, y, yaw, v]` |
| `lqr_fallback_threshold` | 10 | Library match cost above which LQR steering is used instead |
| `weight_time` / `weight_control` / `weight_driveable_area` | 1.2 / 3 / 0.5 | Edge-cost weights |
| `rewire_gamma` | 10 | Scale of the RRT\* rewiring radius |
| `steer_time_max`, `dt` | 1.5 s, 0.1 s | LQR horizon and integration step |

## Version history

| Version | Highlights |
|---|---|
| **V1** (`legacy/kino_rrt_star_v1.py`) | Kinodynamic RRT\* with LQR steering and dynamic-constraint checking |
| **V2** (`legacy/kino_rrt_star_v2.py`) | Precomputed control primitives alongside LQR, circular obstacles, KD-tree rebuilt in batches of 50 |
| **V3** (`kino_rrt_star.py`) | Offline motion library with KD-tree lookup, drivable-area cost map, cached Riccati solutions, cost-biased sampling, Numba JIT kernels, closed-loop demo |

## References

- S. Karaman, E. Frazzoli, *Sampling-based algorithms for optimal motion planning*, IJRR 2011.
- D. J. Webb, J. van den Berg, *Kinodynamic RRT\*: Asymptotically optimal motion planning for robots with linear dynamics*, ICRA 2013.
- A. Perez et al., *LQR-RRT\*: Optimal sampling-based motion planning with automatically derived extension heuristics*, ICRA 2012.

## License

Released under the [MIT License](LICENSE).
