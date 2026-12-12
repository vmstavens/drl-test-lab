# Environments

Environment packages follow the same broad organization as MuJoCo Playground:
the environment class owns the MJX `reset`/`step` lifecycle, while model
constants and optional utilities live in focused sibling modules. The central
`envs.registry` is an adapter over MuJoCo Playground's registry. It registers
project environments with Playground's manipulation suite and keeps only
project metadata and randomizers in a local sidecar.

`grasped_end_dlo/` is organized as follows:

| Module | Responsibility | Why it is separate |
| --- | --- | --- |
| `base.py` | Defines the abstract RL `reset`, `step`, termination, and rendering interface shared by grasped-end tasks. | Common lifecycle behavior is implemented once without choosing a concrete task model. |
| `config.py` | Creates a new mutable configuration for each environment. | Experiments can override parameters without sharing accidental state. |
| `constants.py` | Defines nominal physical values, randomization ranges, reset bounds, and the observation layout. | One source of truth prevents mismatches between model building, training, and evaluation. |
| `dlo.py` | Finds cable joints and applies randomized initial curvature to MJX state. | Initialization math stays independent of episode control flow. |
| `observations.py` | Converts keypoint/target poses into the six-value policy observation and computes pose errors. It supports both MJX/JAX and CPU MuJoCo/NumPy. | Training and demonstration/evaluation code use identical observation semantics. |
| `rewards.py` | Contains pure sparse and dense reward functions plus stable metric names. | Reward changes can be unit-tested without constructing or simulating a model. |
| `viewer.py` | Owns the passive MuJoCo viewer and copies device-side MJX state back to CPU MuJoCo data. | GUI state and host/device synchronization stay out of the JIT-friendly RL path. |
| `__init__.py` | Exposes the public package API and family-level registry helpers. | Callers do not need to depend on the internal file layout. |
| `insert/task.py` | Implements the concrete `GraspedEndDloInsert` task and its pipe-specific shaping condition. | Task semantics do not leak into the abstract family base. |
| `insert/model.py` | Builds the procedural cable, pipe, mocap body, sites, and equality constraint. | Model construction can evolve without growing the RL lifecycle class. |
| `insert/config.py` | Extends the shared configuration with insertion reward settings. | Task defaults remain close to the task that consumes them. |
| `insert/keyframes.py` | Loads and validates versioned keyframe assets before adding them to `MjSpec`. | Authoring files are checked once outside JIT and become native MuJoCo model data. |
| `insert/assets/keyframes/init.json` | Stores the nominal stationary DLO and mocap pose. | Large model state does not live in experiment configuration or Python source. |
| `insert/pipe.py` | Computes whether a point/site is inside the pipe clearance. | Pipe-specific geometry stays inside the insertion task. |
| `insert/randomize.py` | Samples cable/pipe physics and geometry for vectorized training. | Insertion-specific domain randomization is independently configurable. |

The important boundary is:

```text
trainer / evaluator
   |                    |
   v                    v
insert/task.py       insert/randomize.py
   |
   v
base.py
(shared reset/step)
   |    |
   v    v
observations.py  rewards.py
   \    /
    v  v
   MJX state  --------> viewer.py --------> CPU MuJoCo window
```

Not every module participates in every step. Normal training primarily calls
the concrete task through `base.py`; the base delegates numerical details to
the small pure helpers.
The viewer is not involved in headless training, and randomization is not
involved unless a trainer explicitly enables it.

Registered models can be inspected with the task-agnostic viewer tool:

```bash
# Inspect the initial model without advancing time.
uv run python -m tools.view_env GraspedEndDloInsert

# Validate CPU MuJoCo physics, constraints, contacts, and passive settling.
uv run python -m tools.view_env GraspedEndDloInsert --mode cpu

# Exercise reset(), step(), termination, and MJX-to-viewer synchronization.
uv run python -m tools.view_env GraspedEndDloInsert --mode mjx
```

Close the window or press Ctrl-C to exit. `launch_viewer()` shows the initial
CPU model quickly; `render(state)` should be used when inspecting an actual
MJX reset or rollout state. CPU mode calls `mj_step()` with the model timestep.
MJX mode applies zero actions, automatically resets completed episodes, and may
pause while JAX compiles the first reset and step. Both simulation modes batch
physics/control steps to approximately match the requested `--render-fps`.

## Initial keyframes

Concrete tasks select their reset keyframe explicitly in task configuration:

```python
config.reset_keyframe = "init"
```

The insertion model loads `assets/keyframes/init.json`, validates its schema and
finite values, adds it to the procedural `MjSpec`, and compiles it into a native
MuJoCo keyframe. Static and CPU modes restore it with
`mj_resetDataKeyframe()`. The MJX reset path restores the same keyframe before
applying configured reset-position, reset-rotation, and optional curvature
randomization. A missing configured keyframe is an environment-construction
error rather than silently falling back to another state.

### DLO rest curvature

The MJX reset can use the keyframe shape, an angle-based shape, or the default
Bernstein shape. These are actual MuJoCo renders of MJX resets before stepping;
root position and rotation offsets are set to zero to show the shape changes.
The example colors are adjusted for visibility.

![Keyframe, angle and Bernstein DLO reset examples](../docs/figures/dlo-initialization-examples.png)

From left: the unchanged keyframe; a 60° angle around local Z; and a Bernstein
sample with seed 23 and coefficients `[2.30, -0.57, 3.71, -0.55]` 1/m. The
examples are individual resets, not evidence of valid or collision-free starts.

```python
from envs.grasped_end_dlo.insert.config import default_config

config = default_config()  # Bernstein, enabled by default
config.curvature_bernstein_limit_per_m = 5.0

# To choose the keyframe shape instead:
config.initial_curvature_randomization = False

# Or, for the older angle sampler:
config.initial_curvature_randomization = True
config.curvature_mode = "angle_v1"
config.curvature_theta_min = 0.7854  # radians, 45 degrees
config.curvature_theta_max = 1.0472  # radians, 60 degrees
config.curvature_phi_min = 0.0  # radians
config.curvature_phi_max = 6.2832  # radians, approximately 2 pi
```

| Parameter | Meaning |
| --- | --- |
| `initial_curvature_randomization` | When false, retain the keyframe's joint shape; position and rotation randomization still apply. |
| `curvature_mode` | `bernstein_v1` (default) or `angle_v1` when curvature randomization is enabled. |
| `curvature_bernstein_limit_per_m` | Each of four coefficients is sampled independently and uniformly between minus and plus this positive limit; default 5 1/m. |
| `curvature_theta_min/max` | Angle sampler's total rotation magnitude in radians; default 45–60°. |
| `curvature_phi_min/max` | Angle sampler's direction in radians; default 0–2π. It rotates about local Y/Z, so directions with a Y component include twist along the cable's local +Y axis. |
| `curvature_update_ref` | In angle mode, also set the spring rest shape to the initial pose (default true). Bernstein requires this to be true. |
| `reset_pos_min/max`, `reset_rot_min/max` | Per-axis uniform position offsets in metres (default ±0.05 m) and rotation-vector components in radians (default ±15°). |

For Bernstein, the four coefficients are `[x1, x2, z1, z2]` in 1/m. Each
pair weights two cubic basis functions for bending about the cable's local X or
Z axis. The figure below shows the weights and the profile of the rendered
sample. Both profile components are zero at the endpoints; joint rotations
use the local curvature times segment length. The initial pose and episode's
spring reference match. Retrieve the coefficients from
`state.info["curvature_bernstein_coefficients"]`.

![Bernstein basis functions and the rendered sample's curvature](../docs/figures/dlo-bernstein-profile.png)

Static and CPU viewer modes load the keyframe; use `--mode mjx` to view the
randomized resets. To regenerate these images, install the optional publication
dependencies and run the rendering script with a working EGL installation:

```bash
uv sync --frozen --inexact --extra publication
MUJOCO_GL=egl JAX_PLATFORMS=cpu uv run --no-sync python -m tools.render_dlo_initialization --output docs/figures
```

This adapts the Bernstein basis and pose/rest convention from
`dlo-insertion-lab` (`envs/grasped_end_dlo/insert/curvature.py`), with no runtime
dependency. Unlike that workcell's finite, pre-screened profile bank, the
template draws coefficients continuously per reset and does not screen for
collisions, visibility, or physical feasibility. It also does not establish a
tracker-to-material-frame calibration or a learning/normalization contract for
these coefficients. The DLO remains a simulation example; validate the reset
distribution and define task-specific observation and checkpoint contracts
before training. The `WorkbenchReach` learning default is unchanged.

`GraspedEndDloBase` cannot be instantiated directly. Concrete tasks implement
the model-building hook and may override task-specific conditions while
inheriting the shared lifecycle and rendering API.

A family with several tasks should use task packages:

```text
grasped_end_dlo/
├── base.py
├── observations.py
├── rewards.py
├── insert/
│   ├── __init__.py
│   ├── task.py
│   ├── model.py
│   ├── config.py
│   ├── keyframes.py
│   ├── assets/
│   │   └── keyframes/
│   │       └── init.json
│   ├── randomize.py
│   └── xmls/
└── align/
    ├── __init__.py
    ├── task.py
    ├── config.py
    ├── randomize.py
    └── xmls/
```

Each concrete task registers itself from its package `__init__.py`:

```python
from envs.grasped_end_dlo import register_environment
from envs.grasped_end_dlo.insert.config import default_config
from envs.grasped_end_dlo.insert.randomize import domain_randomize
from envs.grasped_end_dlo.insert.task import GraspedEndDloInsert

register_environment(
    "GraspedEndDloInsert",
    GraspedEndDloInsert,
    default_config,
    domain_randomizer=domain_randomize,
)
```

Built-in task packages must also be imported by
`envs.grasped_end_dlo.__init__` so their registration runs before a caller
asks the registry to load them. External projects can register tasks during
their own package initialization.

Training code can then remain task-agnostic:

```python
from envs import registry

env = registry.load("GraspedEndDloInsert", config_overrides=overrides)
domain_randomizer = registry.get_domain_randomizer("GraspedEndDloInsert")
```

Because project environments are registered with Playground, established code
can also load them directly:

```python
from mujoco_playground import registry

env = registry.load("GraspedEndDloInsert")
```

Use the project adapter when domain-randomizer lookup or project suite metadata
is needed; Playground does not currently provide a public API for registering
either of those.

`supermimic_reach.py` and `supermimic_hand.py` define isolated research variants:
dense reaching, fixed-goal LEAP cube reorientation and commanded cube rotation.
They declare world-state, goal and actuator hooks for learned dynamics while
keeping physics outside the learner. The hand uses Playground's pinned robot
assets and explicit executed-increment feedback. See
[the benchmark contracts](../docs/methods/supermimic.md).
