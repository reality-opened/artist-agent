# GraspGenX as a service

[GraspGenX](https://github.com/NVlabs/GraspGenX) is NVIDIA's model that looks at the 3D points of an object and
proposes ways for a gripper to take hold of it. It needs Linux and a large set of packages, and is fastest on an NVIDIA
GPU, so it runs apart from the program that drives the arm. `service.py` puts it behind a small web address with a password; the arm's server asks it over the
network and checks every proposal itself before anything moves.

Without this service the arm still works: `propose_grasps` with `method="top_down"` uses a plain rule instead.

## What it offers

| Address | Does |
|---|---|
| `GET /health` | Says that it runs. The only address without the token |
| `GET /metadata` | Weights, planners, the grippers it knows by name, limits |
| `POST /grasps` | Points of up to 16 objects, or 3D models of parts (STL, PLY, OBJ), in; ranked grasps out |

- **Gripper:** its measurements, or one of 26 names such as `robotiq_2f_85` or `franka_panda`. The service knows nothing
  about the SO-101; `graspgen.py` sends that gripper's measurements. Another arm can use the same service.
- **Weights:** `official` (as NVIDIA released them) or `so101` (tuned for the SO-101 jaws by roboticascent).
- **Planner:** `graspmoe` (the model plus top-down grasps around the object's box) or `diffusion` (the model alone).

The exact fields are in the docstrings of `service.py`. Lengths are in metres, and the points need z up.

## Put it on Modal

[Modal](https://modal.com) rents GPUs by the second and stops them when nobody asks. Once per workspace:

```bash
pip install modal
modal setup                       # opens the browser to sign in
modal environment create graspgen # apart from everything else in the workspace
python -c "import secrets; print(secrets.token_urlsafe(32))"            # the token: keep it
modal secret create --env graspgen graspgen GRASPGEN_TOKEN=<the token>
```

Then, from this folder, now and after every change:

```bash
modal deploy --env graspgen modal_app.py
```

The first deployment downloads about 2 GB of weights into the image and takes a while. It prints the address. The first
request after a quiet five minutes waits for a GPU to start.

## Or on your own computer

Linux, or WSL on Windows. An NVIDIA GPU with 4 GB is enough. Without one it uses the processor: on a laptop with an
Intel Core Ultra 5 225H the first request took 13 s and later ones about 1 s for 100 grasps.

```bash
uv sync
GRASPGEN_TOKEN=<the token> uv run service.py --data ~/graspgen-data --download
```

It listens on `http://127.0.0.1:8300`, on this machine only.

## Tell the arm

Set both for the program that starts the arm's `server.py` (with openreality-mcp: under `env` in `hardware.json`):

```
GRASPGEN_URL=https://...modal.run
GRASPGEN_TOKEN=<the token>
```

`grasp_planner_status` then says `ready`.

## Licences

The GraspGenX code is Apache-2.0. Both sets of weights are under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/): read
it before paid work, and pass it on with the weights if you hand them to anybody. The gripper measurements come from
[gripper_descriptions](https://huggingface.co/datasets/adithyamurali/gripper_descriptions) (MIT). Nothing of these is in
this repository; they are downloaded at pinned versions.
