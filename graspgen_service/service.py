"""GraspGenX (github.com/NVlabs/GraspGenX) as a small HTTP service: object points or part meshes in, ranked grasps out.

It knows nothing about our arm: any gripper that GraspGenX can be told about works, so several robots can share one
service. It replaces the project's own server, which has no password, and its MCP server, which leaves out the direction
of the gripper. Runs on Modal (modal_app.py) or on any Linux machine; without an NVIDIA GPU on the CPU, which took about
1 s for 100 grasps on a laptop (Core Ultra 5 225H) once loaded:

    GRASPGEN_TOKEN=... GRASPGEN_DATA=~/graspgen-data python service.py --port 8300

    GET  /health    {"status": "ok"}, without a token
    GET  /metadata  weights, planners, named grippers, limits
    POST /grasps    see parse_request; the answer:
        {"objects": [{"id", "considered", "problem": null | why there are none, "points": the points used (meshes only),
                      "grasps": [{"rank", "score", "position": [x, y, z], "orientation": [x, y, z, w], "generator"}]}],
         "weights", "planner", "ms"}

Metres. Grasps are poses of the gripper's base frame, +Z the approach and +X the way the jaws close, in the frame the
points came in (for a mesh: the mesh's own). That frame needs z up: one of the two generators only looks from above.
Field names follow the DimOS grasp proposals. Every request carries `Authorization: Bearer <GRASPGEN_TOKEN>`.
"""

import argparse
import base64
import binascii
import hmac
import io
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

WEIGHTS = {  # name -> (Hugging Face repo, pinned revision, folder with gen/ and dis/)
    "official": ("adithyamurali/GraspGenXModel", "7c834043c11a11417e31d6d5ea9355801e40a2c1", "release"),
    "so101": ("roboticascent/graspgenx-so101", "8d976fd40557bbc9ce696451e32404e9a1091060", "."),
}
GRIPPERS = ("adithyamurali/gripper_descriptions", "19a03c00d19aeaf052d0f6801f0041982d676e8a",
            "gripper_descriptions/assets/x_grippers")
PLANNERS = {  # diffusion: the model alone; graspmoe: the model plus top-down grasps around the object's box
    "diffusion": (),
    "graspmoe": ("moe_num_yaws", "moe_z_offsets_cm", "moe_outlier_threshold", "moe_outlier_k", "moe_obb_mode",
                 "moe_skip_obb_rule", "moe_obb_density", "moe_obb_position_spacing_cm")}
MESH_FORMATS = ("stl", "ply", "obj")
MIN_POINTS = 100  # GraspGenX refuses fewer
MAX_BODY, MAX_OBJECTS, MAX_POINTS, MAX_GRASPS, MESH_POINTS = 32 * 1024 * 1024, 16, 100_000, 2000, 4096
SWEEP = ("extents_open", "offset_open", "extents_mid", "offset_mid")
GRIPPER_TYPES = {"parallel_2f": 0, "revolute_2f": 1, "revolute_3f": 2}


class BadRequest(ValueError):
    pass


@dataclass
class GraspRequest:
    clouds: dict[str, np.ndarray]
    meshes: dict[str, tuple[bytes, str, float]]  # id -> (file, format, scale to metres)
    gripper: dict | str
    weights: str = "official"
    planner: str = "graspmoe"
    num_grasps: int = 200
    limit: int = 100
    seed: int | None = None
    options: dict = field(default_factory=dict)


def _whole(body: dict, name: str, default: int, top: int) -> int:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= top:
        raise BadRequest(f"{name} must be a whole number from 1 to {top}")
    return value


def _choice(body: dict, name: str, default: str, choices) -> str:
    value = body.get(name, default)
    if value not in choices:
        raise BadRequest(f"{name} must be one of {sorted(choices)}")
    return value


def sweep_volume(gripper: dict) -> dict:
    """The gripper as GraspGenX conditions on it: the box between the fingers, open and half open, in metres."""
    unknown, missing = set(gripper) - {*SWEEP, "gripper_type", "fingertip_depth"}, set(SWEEP) - set(gripper)
    if unknown or missing:
        raise BadRequest(f"gripper: unknown {sorted(unknown)}, missing {sorted(missing)}")
    try:
        out = {name: np.asarray(gripper[name], np.float32).reshape(3) for name in SWEEP}
        out["gripper_type"] = int(gripper.get("gripper_type", 0))
        depth = gripper.get("fingertip_depth")
        out["fingertip_depth"] = float(out["offset_open"][2] + out["extents_open"][2] / 2 if depth is None else depth)
    except (TypeError, ValueError) as e:
        raise BadRequest(f"gripper: {e}") from e
    sizes = np.concatenate([out["extents_open"], out["extents_mid"], [out["fingertip_depth"]]])
    if not np.isfinite(np.concatenate([out[name] for name in SWEEP])).all() or not (sizes > 0).all() or sizes.max() > 1:
        raise BadRequest("gripper: sizes must be positive, finite and in metres")
    if out["gripper_type"] not in GRIPPER_TYPES.values():
        raise BadRequest(f"gripper: gripper_type must be one of {GRIPPER_TYPES}")
    return out


def parse_request(body) -> GraspRequest:
    """objects: [{"id": str, "points": [[x, y, z], ...]} or {"id": str, "mesh": base64, "format": "stl", "scale": 0.001}];
    gripper: a name from /metadata, or {extents_open, offset_open, extents_mid, offset_mid[, gripper_type,
    fingertip_depth]}; optional weights, planner, num_grasps (tried), limit (returned), seed, options (graspmoe knobs)."""
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object")
    known = {"objects", "gripper", "weights", "planner", "num_grasps", "limit", "seed", "options"}
    if unknown := set(body) - known:
        raise BadRequest(f"unknown fields {sorted(unknown)}; known: {sorted(known)}")
    objects = body.get("objects")
    if not isinstance(objects, list) or not 1 <= len(objects) <= MAX_OBJECTS:
        raise BadRequest(f"objects must be a list of 1 to {MAX_OBJECTS}")
    clouds, meshes = {}, {}
    for obj in objects:
        if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or obj["id"] in {**clouds, **meshes}:
            raise BadRequest("every object needs its own id (a string)")
        name = obj["id"]
        if "mesh" in obj:
            try:
                data, scale = base64.b64decode(obj["mesh"], validate=True), float(obj.get("scale", 1.0))
            except (binascii.Error, TypeError, ValueError) as e:
                raise BadRequest(f"object {name}: mesh must be base64 and scale a number ({e})") from e
            if obj.get("format") not in MESH_FORMATS or not 0 < scale < np.inf:
                raise BadRequest(f"object {name}: format must be one of {MESH_FORMATS} and scale positive")
            meshes[name] = (data, obj["format"], scale)
            continue
        try:
            points = np.asarray(obj.get("points"), np.float32)
        except (TypeError, ValueError) as e:
            raise BadRequest(f"object {name}: points must be a list of [x, y, z] ({e})") from e
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) <= MAX_POINTS or not np.isfinite(points).all():
            raise BadRequest(f"object {name}: points must be up to {MAX_POINTS} finite [x, y, z] rows")
        clouds[name] = points
    gripper = body.get("gripper")
    if isinstance(gripper, dict):
        gripper = sweep_volume(gripper)
    elif not isinstance(gripper, str):
        raise BadRequest("gripper must be a name from /metadata or its sweep volume")
    planner, options, seed = _choice(body, "planner", "graspmoe", PLANNERS), body.get("options", {}), body.get("seed")
    if not isinstance(options, dict) or set(options) - set(PLANNERS[planner]):
        raise BadRequest(f"options for {planner} are {sorted(PLANNERS[planner])}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise BadRequest("seed must be a whole number")
    return GraspRequest(clouds, meshes, gripper, _choice(body, "weights", "official", WEIGHTS), planner,
                        _whole(body, "num_grasps", 200, MAX_GRASPS), _whole(body, "limit", 100, MAX_GRASPS), seed, options)


def quaternion(R) -> list[float]:
    """[x, y, z, w] of a rotation matrix, w >= 0."""
    w, x, y, z = (0.5 * np.sqrt(max(0.0, 1 + a * R[0, 0] + b * R[1, 1] + c * R[2, 2]))
                  for a, b, c in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
    largest = int(np.argmax([w, x, y, z]))
    pairs = {"wx": R[2, 1] - R[1, 2], "wy": R[0, 2] - R[2, 0], "wz": R[1, 0] - R[0, 1],
             "xy": R[1, 0] + R[0, 1], "xz": R[0, 2] + R[2, 0], "yz": R[2, 1] + R[1, 2]}
    row = {0: (4 * w * w, pairs["wx"], pairs["wy"], pairs["wz"]), 1: (pairs["wx"], 4 * x * x, pairs["xy"], pairs["xz"]),
           2: (pairs["wy"], pairs["xy"], 4 * y * y, pairs["yz"]), 3: (pairs["wz"], pairs["xz"], pairs["yz"], 4 * z * z)}
    q = np.array(row[largest], float)
    q *= np.sign(q[0]) or 1.0
    q /= np.linalg.norm(q)
    return [float(v) for v in (q[1], q[2], q[3], q[0])]


class GraspGenX:
    """The models, loaded on first use and kept. One request at a time: they share the GPU and the random state."""

    def __init__(self, data: Path):
        self.data, self._models, self._lock = Path(data), {}, threading.Lock()
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"  # other people's weight files: load tensors, never run code
        sys.modules["graspgenx._setup_dependencies"] = None  # its import hook would clone the latest, unpinned weights

    @staticmethod
    def download(data: Path) -> None:
        """The pinned weights and the named grippers' sweep volumes (their config files only)."""
        from huggingface_hub import snapshot_download

        for name, (repo, revision, folder) in WEIGHTS.items():
            snapshot_download(repo, revision=revision, local_dir=Path(data) / name,
                              allow_patterns=[f"{folder}/*" if folder != "." else "*"])
        repo, revision, folder = GRIPPERS
        snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=Path(data) / "grippers",
                          allow_patterns=[f"{folder}/*/config.json"])

    def _gripper_files(self) -> dict[str, Path]:
        return {p.parent.name: p for p in (self.data / "grippers" / GRIPPERS[2]).glob("*/config.json")}

    def named_gripper(self, name: str) -> dict:
        path = self._gripper_files().get(name)
        if path is None:
            raise BadRequest(f"no gripper called {name!r}; /metadata lists them")
        config = json.loads(path.read_text(encoding="utf-8"))
        box = config["sweep_volume"]
        return sweep_volume(dict(extents_open=box["extents"], offset_open=box["offset"], extents_mid=box["extents2"],
                                 offset_mid=box["offset2"], gripper_type=GRIPPER_TYPES.get(config.get("type"), 0),
                                 fingertip_depth=config["fingertip"][-1]))

    def metadata(self) -> dict:
        return dict(weights=sorted(WEIGHTS), planners={k: list(v) for k, v in PLANNERS.items()},
                    grippers=sorted(self._gripper_files()), loaded=sorted(self._models), mesh_formats=list(MESH_FORMATS),
                    limits=dict(objects=MAX_OBJECTS, min_points=MIN_POINTS, max_points=MAX_POINTS, max_grasps=MAX_GRASPS))

    def _model(self, name: str):
        if name not in self._models:
            import torch
            from graspgenx.grasp_server import load_grasp_gen_model
            from graspgenx.utils.checkpoint_io import load_model_cfg

            if not torch.cuda.is_available():  # GraspGenX moves everything to the GPU outright: here it stays on the CPU
                torch.Tensor.cuda = torch.nn.Module.cuda = lambda self, *_, **__: self
                # With a thread on every core they wait for each other: 17 s on all 14 cores of a laptop, 1 s on 4 to 10
                torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            root = self.data / name / WEIGHTS[name][2]
            cfg = load_model_cfg(str(root / "gen"), str(root / "dis"))
            self._models[name] = (cfg, load_grasp_gen_model(cfg))
        return self._models[name]

    @staticmethod
    def mesh_points(data: bytes, kind: str, scale: float, seed: int | None) -> np.ndarray:
        import trimesh

        try:
            mesh = trimesh.load(io.BytesIO(data), file_type=kind, force="mesh")
            points, _ = trimesh.sample.sample_surface(mesh, MESH_POINTS, seed=seed)
        except Exception as e:  # trimesh raises whatever its parsers do on a broken file
            raise BadRequest(f"the {kind} mesh cannot be read: {type(e).__name__}: {e}") from e
        return np.asarray(points, np.float32) * scale

    def plan(self, points: np.ndarray, request: GraspRequest) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(poses (K, 4, 4), scores (K,), which generator made each), in no particular order."""
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.samplers import run_planner_on_object
        from graspgenx.x_grippers import make_sweep_volume_gripper_info

        gripper = self.named_gripper(request.gripper) if isinstance(request.gripper, str) else request.gripper
        with self._lock:
            cfg, model = self._model(request.weights)
            sampler = GraspGenXSampler(cfg, gripper_info=make_sweep_volume_gripper_info(**gripper), model=model)
            if request.seed is not None:
                torch.manual_seed(request.seed)
                np.random.seed(request.seed % 2**32)
            poses, scores, made_by, _ = run_planner_on_object(
                points, sampler, planner=request.planner, num_grasps=request.num_grasps,
                topk_num_grasps=-1 if request.planner == "graspmoe" else request.num_grasps, **request.options)
        return np.asarray(poses, float).reshape(-1, 4, 4), np.asarray(scores, float).reshape(-1), list(made_by)


def answer(planner, request: GraspRequest) -> dict:
    started, out = time.monotonic(), []
    sampled = {name: planner.mesh_points(*mesh, request.seed) for name, mesh in request.meshes.items()}
    for name, points in {**request.clouds, **sampled}.items():
        entry = dict(id=name, considered=0, problem=None, points=points.tolist() if name in sampled else None, grasps=[])
        out.append(entry)
        if len(points) < MIN_POINTS:
            entry["problem"] = f"only {len(points)} points; at least {MIN_POINTS} are needed"
            continue
        poses, scores, made_by = planner.plan(points, request)
        entry["considered"] = len(poses)
        if not len(poses):
            entry["problem"] = "GraspGenX found no grasp for this shape and gripper"
        entry["grasps"] = [
            dict(rank=rank, score=float(scores[k]), position=poses[k][:3, 3].tolist(),
                 orientation=quaternion(poses[k][:3, :3]), generator=made_by[k])
            for rank, k in enumerate(np.argsort(-scores)[:request.limit])]
    return dict(objects=out, weights=request.weights, planner=request.planner,
                ms=round(1000 * (time.monotonic() - started)))


def create_app(planner, token: str) -> Starlette:
    if len(token) < 16:
        raise ValueError("GRASPGEN_TOKEN must be set, to at least 16 characters")

    def refused(request: Request) -> JSONResponse | None:
        given = request.headers.get("authorization", "")
        if hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            return None
        return JSONResponse(dict(error="missing or wrong token"), 401)

    async def health(_: Request) -> JSONResponse:
        return JSONResponse(dict(status="ok"))

    async def metadata(request: Request) -> JSONResponse:
        return refused(request) or JSONResponse(planner.metadata())

    async def grasps(request: Request) -> JSONResponse:
        if denied := refused(request):
            return denied
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                return JSONResponse(dict(error=f"the body is over {MAX_BODY // 2**20} MB"), 413)
        try:
            return JSONResponse(await run_in_threadpool(lambda: answer(planner, parse_request(json.loads(body)))))
        except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as e:
            return JSONResponse(dict(error=str(e)), 400)

    async def failed(_: Request, e: Exception) -> JSONResponse:  # Starlette still logs the traceback
        return JSONResponse(dict(error=f"GraspGenX failed: {type(e).__name__}: {e}"), 500)

    return Starlette(routes=[Route("/health", health), Route("/metadata", metadata),
                             Route("/grasps", grasps, methods=["POST"])], exception_handlers={500: failed})


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="stay on this machine unless the network in between is private")
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--data", type=Path, default=os.environ.get("GRASPGEN_DATA", "graspgen-data"))
    ap.add_argument("--download", action="store_true", help="fetch the pinned weights into --data first")
    args = ap.parse_args()
    data = Path(args.data).expanduser()
    if args.download:
        GraspGenX.download(data)
    uvicorn.run(create_app(GraspGenX(data), os.environ.get("GRASPGEN_TOKEN", "")), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
