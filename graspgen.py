"""Client for the GraspGenX service (graspgen_service/). Millimetres here, metres on the wire.

The service is named by two environment variables, GRASPGEN_URL and GRASPGEN_TOKEN. The arm works without it: then only
the top-down rule of grasping.py proposes grasps.
"""

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import numpy as np

# The SO-101 jaws as GraspGenX conditions on them (m), and its gripper frame seen from the URDF's gripper_link: +Z along
# the fingers, +X the way the jaws close, the origin 80 mm behind the wrist roll axis, where the released weights expect
# a gripper's base. From roboticascent/graspgenx-so101 (grasp_frame.json, revision 8d976fd), measured on the meshes with
# the jaw open at 1.0 rad; both the official and the SO-101 weights use this frame.
SO101 = dict(extents_open=[0.07, 0.018, 0.032], offset_open=[0.0, 0.0, 0.142], extents_mid=[0.037, 0.018, 0.056],
             offset_mid=[-0.0155, 0.0, 0.156], gripper_type=1, fingertip_depth=0.184)
SO101_FRAME_IN_GRIPPER_LINK_MM = np.array([[1.0, 0, 0, 22.5], [0, -1.0, 0, 0], [0, 0, -1.0, 80.0], [0, 0, 0, 1.0]])
MESH_FORMATS = ("stl", "ply", "obj")


class GraspGenError(RuntimeError):
    pass


@dataclass
class Proposals:
    """One object's grasps, best first: poses of GraspGenX's gripper frame (4x4, mm), in the frame the points came in."""

    poses: np.ndarray
    scores: np.ndarray
    made_by: list[str]
    considered: int
    problem: str | None
    points_mm: np.ndarray


def rotation_matrix(q) -> np.ndarray:
    """From a quaternion [x, y, z, w]."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GraspGen:
    def __init__(self, url: str, token: str, timeout_s: float = 150.0):
        parts = urlsplit(url)
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")):
            raise GraspGenError(f"GRASPGEN_URL must be https (or http on this machine), not {url!r}: it carries the token")
        self.url = url.rstrip("/")
        # Modal answers a slow call (a GPU starting from cold) with redirects to where the result will be
        self._http = httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=timeout_s, follow_redirects=True)

    @classmethod
    def from_env(cls) -> "GraspGen | None":
        url, token = os.environ.get("GRASPGEN_URL"), os.environ.get("GRASPGEN_TOKEN")
        if not url:
            return None
        if not token:
            raise GraspGenError("GRASPGEN_URL is set but GRASPGEN_TOKEN is not")
        return cls(url, token)

    def _ask(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            reply = self._http.request(method, self.url + path, json=body)
        except httpx.HTTPError as e:
            raise GraspGenError(f"the GraspGenX service at {self.url} did not answer: {type(e).__name__}: {e}") from e
        try:
            answer = reply.json()
        except ValueError:
            answer = {}
        if reply.status_code != 200:
            raise GraspGenError(f"the GraspGenX service refused: {answer.get('error') or f'HTTP {reply.status_code}'}")
        return answer

    def metadata(self) -> dict:
        return self._ask("GET", "/metadata")

    def _grasps(self, objects: list[dict], clouds: dict[str, np.ndarray], **request) -> dict[str, Proposals]:
        answer = self._ask("POST", "/grasps", dict(objects=objects, **request))
        out = {}
        for entry in answer["objects"]:
            grasps = entry["grasps"]
            poses = np.tile(np.eye(4), (len(grasps), 1, 1))
            for pose, g in zip(poses, grasps):
                pose[:3, :3], pose[:3, 3] = rotation_matrix(g["orientation"]), np.asarray(g["position"], float) * 1000.0
            points = clouds[entry["id"]] if entry["points"] is None else np.asarray(entry["points"], float) * 1000.0
            out[entry["id"]] = Proposals(poses, np.array([g["score"] for g in grasps], float),
                                         [g["generator"] for g in grasps], entry["considered"], entry["problem"], points)
        return out

    def propose(self, clouds_mm: dict[str, np.ndarray], gripper=SO101, **request) -> dict[str, Proposals]:
        """Grasps for seen objects: id -> points, in a frame with z up. request: weights, planner, num_grasps, limit,
        seed, options (graspgen_service/service.py, parse_request)."""
        objects = [dict(id=name, points=np.round(np.asarray(p, float) / 1000.0, 5).tolist())
                   for name, p in clouds_mm.items()]
        return self._grasps(objects, clouds_mm, gripper=gripper, **request)

    def propose_for_part(self, path: Path, mm_per_unit: float = 1.0, gripper=SO101, **request) -> Proposals:
        """Grasps for a part from its 3D model, in the model's own frame (which needs z up, as the part will lie)."""
        kind = path.suffix.lower().lstrip(".")
        if kind not in MESH_FORMATS:
            raise GraspGenError(f"{path.name}: the model must be one of {MESH_FORMATS}")
        mesh = dict(id=path.stem, mesh=base64.b64encode(path.read_bytes()).decode(), format=kind, scale=mm_per_unit / 1000)
        return self._grasps([mesh], {}, gripper=gripper, **request)[path.stem]
