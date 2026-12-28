"""SO-101 URDF forward kinematics and damped-least-squares IK in LeRobot degree space.

Ported from reality-opened/artist (kinematics.py and teleop.py solve_ik; authors galois777,
David Zhang, Hillysilly). The numerics are unchanged so solutions match the artist teleop
daemon; only the interface moved from raw ticks to LeRobot MotorNormMode.DEGREES values,
whose zero (the calibration range midpoint) is also the URDF zero.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

import numpy as np
from lerobot.motors import MotorCalibration

URDF = Path(__file__).parent / "urdf" / "so101_new_calib.urdf"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TICKS_PER_TURN = 4095  # LeRobot's degree conversion divides by STS3215 resolution - 1
DOWN = np.array([0.0, 0.0, -1.0])  # the jaw axis pointing straight at the bench


def _floats(text: str) -> np.ndarray:
    return np.array(text.split(), dtype=float)


def rotation(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


class Kinematics:
    def __init__(self, urdf: Path = URDF):
        root = ET.parse(urdf).getroot()
        self.joints: dict[str, dict] = {}
        self.by_child: dict[str, dict] = {}
        for j in root.findall("joint"):
            origin = j.find("origin")
            roll, pitch, yaw = _floats(origin.get("rpy", "0 0 0"))
            t = np.eye(4)
            t[:3, :3] = rotation([0, 0, 1], yaw) @ rotation([0, 1, 0], pitch) @ rotation([1, 0, 0], roll)
            t[:3, 3] = _floats(origin.get("xyz", "0 0 0"))
            axis, limit = j.find("axis"), j.find("limit")
            record = dict(
                name=j.get("name"),
                kind=j.get("type"),
                origin=t,
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                axis=_floats(axis.get("xyz")) if axis is not None else None,
                limits=(float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else None,
            )
            self.joints[record["name"]] = record
            self.by_child[record["child"]] = record
        self.inertia = {  # link -> (mass kg, centre of mass in the link frame, m)
            link.get("name"): (float(i.find("mass").get("value")), _floats(i.find("origin").get("xyz")))
            for link in root.findall("link") if (i := link.find("inertial")) is not None}

    def _joints_above(self, link: str) -> set[str]:
        names = set()
        while link in self.by_child:
            names.add(self.by_child[link]["name"])
            link = self.by_child[link]["parent"]
        return names

    def fk(self, radians, link: str = "gripper_frame_link") -> np.ndarray:
        """Link pose in the base frame (m); joints outside JOINTS (the jaw) are taken at zero."""
        q = dict(zip(JOINTS, radians))
        chain = []
        while link in self.by_child:
            joint = self.by_child[link]
            chain.append(joint)
            link = joint["parent"]
        result = np.eye(4)
        for joint in reversed(chain):
            result = result @ joint["origin"]
            if joint["kind"] != "fixed":
                r = np.eye(4)
                r[:3, :3] = rotation(joint["axis"], q.get(joint["name"], 0.0))
                result = result @ r
        return result

    def tool_and_axes(self, radians) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The gripper_frame pose and, for each of JOINTS, a point on its axis and the axis direction (rows): all in the
        base frame (m), from one pass along the arm. What an analytic Jacobian needs."""
        chain, link = [], "gripper_frame_link"
        while link in self.by_child:
            chain.append(self.by_child[link])
            link = chain[-1]["parent"]
        T, points, axes = np.eye(4), np.zeros((len(JOINTS), 3)), np.zeros((len(JOINTS), 3))
        for joint in reversed(chain):
            T = T @ joint["origin"]
            if joint["name"] in JOINTS:
                k = JOINTS.index(joint["name"])
                points[k], axes[k] = T[:3, 3], T[:3, :3] @ joint["axis"]
                r = np.eye(4)
                r[:3, :3] = rotation(joint["axis"], radians[k])
                T = T @ r
        return T, points, axes

    def gravity_torque(self, radians, joint: str, point_masses=()) -> float:
        """Static gravity torque (N.m) about `joint`'s axis from every link beyond it plus `point_masses` carried
        beyond it ((kg, base-frame position in m) pairs), base z up. Positive turns the joint toward larger angles."""
        T = self.fk(radians, link=self.joints[joint]["child"])
        pivot, axis = T[:3, 3], T[:3, :3] @ self.joints[joint]["axis"]
        weight = np.array([0.0, 0.0, -9.81])
        tau = 0.0
        for link, (mass, com) in self.inertia.items():
            if joint in self._joints_above(link):
                L = self.fk(radians, link=link)
                tau += np.cross(L[:3, :3] @ com + L[:3, 3] - pivot, mass * weight) @ axis
        for mass, at in point_masses:
            tau += np.cross(np.asarray(at, float) - pivot, mass * weight) @ axis
        return float(tau)


class IKSolution(NamedTuple):
    joints_deg: np.ndarray  # the five arm joints, LeRobot degrees, JOINTS order
    xyz: list[float]  # model gripper_frame position (m, URDF base frame)
    jaw_axis: list[float]  # gripper_frame z axis in the base frame; [0, 0, -1] = jaws down


class PoseSolution(NamedTuple):
    joints_deg: np.ndarray  # the five arm joints, model angles, JOINTS order
    off_mm: float  # how far the tool point ends from where it was asked to be
    aim_off_deg: float  # between the jaw axis reached and the one asked for
    twist_off_deg: float  # how far the jaws end up turned about that axis from what was asked


def joint_bounds_deg(
    kin: Kinematics, calibration: dict[str, MotorCalibration], margin_ticks: int = 10, offsets_deg=None,
    urdf_exempt: tuple[str, ...] = ()
) -> tuple[np.ndarray, np.ndarray]:
    """Reading-space bounds (LeRobot degrees): URDF limits, which hold for model angle = reading + offset, intersected
    with the calibrated tick range shrunk by a margin (teleop used 8 + 2). urdf_exempt: (joint, "lo"|"hi") style
    names "joint:lo" whose URDF side is replaced by a measured mechanical stop elsewhere."""
    offsets = np.zeros(len(JOINTS)) if offsets_deg is None else np.asarray(offsets_deg, float)
    lo, hi = [], []
    for name, off in zip(JOINTS, offsets):
        cal = calibration[name]
        mid = (cal.range_min + cal.range_max) / 2
        urdf_lo, urdf_hi = np.degrees(kin.joints[name]["limits"]) - off
        if f"{name}:lo" in urdf_exempt:
            urdf_lo = -np.inf
        if f"{name}:hi" in urdf_exempt:
            urdf_hi = np.inf
        lo.append(max(urdf_lo, (cal.range_min + margin_ticks - mid) * 360 / TICKS_PER_TURN))
        hi.append(min(urdf_hi, (cal.range_max - margin_ticks - mid) * 360 / TICKS_PER_TURN))
    return np.array(lo), np.array(hi)


def angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def angle_from_down(axis) -> float:
    """Degrees between a jaw axis and straight down."""
    return angle_deg(axis, DOWN)


def toward_down(axis, t: float) -> np.ndarray:
    """The jaw axis a fraction t of the way from `axis` to straight down, along the great circle."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    theta = np.radians(angle_from_down(a))
    if theta < 1e-6:
        return DOWN.copy()
    v = (np.sin((1 - t) * theta) * a + np.sin(t * theta) * DOWN) / np.sin(theta)
    return v / np.linalg.norm(v)


def _dls(kin: Kinematics, q, target, axis, lo, hi, w: float, pin: bool = False):
    for _ in range(200):
        T = kin.fk(q)
        err = [target - T[:3, 3]]
        if axis is not None:
            err.append(w * (axis - T[:3, 2]))
        err = np.concatenate(err)
        if np.linalg.norm(err) < 1e-4:
            break
        J = []
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = 1e-5
            Tp, Tm = kin.fk(q + dq), kin.fk(q - dq)
            col = [(Tp[:3, 3] - Tm[:3, 3]) / 2e-5]
            if axis is not None:
                col.append(w * (Tp[:3, 2] - Tm[:3, 2]) / 2e-5)
            J.append(np.concatenate(col))
        J = np.array(J).T
        step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(err)), err)
        if pin:  # a joint at its limit and pushed further stays there; the others solve without it
            stuck = ((q <= lo + 1e-9) & (step < 0)) | ((q >= hi - 1e-9) & (step > 0))
            if stuck.any():
                J[:, stuck] = 0.0
                step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(err)), err)
        q = np.clip(q + step, lo, hi)
    T = kin.fk(q)
    return q, np.linalg.norm(target - T[:3, 3])


def solve_pose(kin: Kinematics, start_deg, pose, lo_deg, hi_deg, tool_point_m=(0.0, 0.0, 0.0), search: bool = True,
               max_off_mm: float = 3.0) -> PoseSolution:
    """The arm posture that comes nearest a full gripper_frame pose (4x4, base frame, m).

    Five joints cannot take every pose: the jaws can only tilt in the vertical plane through the shoulder. So the point
    `tool_point_m` of the gripper frame is put where the pose puts it, the direction of the jaws comes as near as it can,
    and the solution says how near. Damped least squares with an analytic Jacobian; search tries postures and wrist
    turns across the workspace, search=False only continues from start (the next step of a path). Among the solutions
    within max_off_mm the best aimed wins; with none, the one that gets nearest."""
    lo, hi, start = np.radians(lo_deg), np.radians(hi_deg), np.radians(np.asarray(start_deg, float))
    pose, offset = np.asarray(pose, float), np.asarray(tool_point_m, float)
    target, aim, close = pose[:3, :3] @ offset + pose[:3, 3], pose[:3, 2], pose[:3, 0]
    seeds = [start]
    if search:
        T, _, axes = kin.tool_and_axes(start)
        turn = np.arctan2(target[1], target[0]) - np.arctan2(T[1, 3], T[0, 3])
        pan = start[0] + np.sign(axes[0, 2]) * ((turn + np.pi) % (2 * np.pi) - np.pi)
        folds = [lo[1:4] + (hi[1:4] - lo[1:4]) * np.array(f) for f in ((0.35, 0.65, 0.6), (0.6, 0.4, 0.9), (0.6, 0.65, 0.5))]
        rolls = [lo[4] + (hi[4] - lo[4]) * f for f in (0.15, 0.5, 0.85)]
        seeds += [np.clip(np.array([pan, *fold, roll]), lo, hi) for fold in folds for roll in rolls]

    def off(q) -> PoseSolution:
        T = kin.fk(q)
        untwisted = close - (close @ T[:3, 2]) * T[:3, 2]  # the closing direction asked for, square to the jaws reached
        return PoseSolution(np.degrees(q), 1000.0 * float(np.linalg.norm(T[:3, :3] @ offset + T[:3, 3] - target)),
                            angle_deg(T[:3, 2], aim), angle_deg(T[:3, 0], untwisted))

    found = []
    for q in seeds:
        q = np.clip(q, lo, hi)
        for weight, rounds in ((0.1, 60), (0.01, 25)):  # turn the jaws first, then put the point exactly
            for _ in range(rounds):
                T, points, axes = kin.tool_and_axes(q)
                at = T[:3, :3] @ offset + T[:3, 3]
                err = np.concatenate([target - at, weight * (aim - T[:3, 2]), weight * (close - T[:3, 0])])
                J = np.vstack([np.cross(axes, at - points).T, weight * np.cross(axes, T[:3, 2]).T,
                               weight * np.cross(axes, T[:3, 0]).T])
                step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(5), J.T @ err)
                stuck = ((q <= lo + 1e-9) & (step < 0)) | ((q >= hi - 1e-9) & (step > 0))
                if stuck.any():
                    J[:, stuck] = 0.0
                    step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(5), J.T @ err)
                step *= min(1.0, 0.3 / max(np.abs(step).max(), 1e-12))
                q = np.clip(q + step, lo, hi)
                if np.abs(step).max() < 1e-5:
                    break
        found.append(off(q))
    near = [s for s in found if s.off_mm <= max_off_mm]
    if not near:
        return min(found, key=lambda s: s.off_mm)
    best = min(s.aim_off_deg + s.twist_off_deg for s in near)
    return min((s for s in near if s.aim_off_deg + s.twist_off_deg <= best + 1.0),
               key=lambda s: np.abs(s.joints_deg - np.degrees(start)).max())


def solve_ik(kin: Kinematics, start_deg, xyz, down: bool, lo_deg, hi_deg, multi_seed: bool = True, axis=None,
             weights=(0.3, 0.1, 0.03), pin: bool = False) -> IKSolution:
    """Damped least squares on position (+ jaws pointing down), 28 seeds; the solution nearest start wins.

    multi_seed=False keeps only the start as a seed: for short, warm-started path segments, it is far
    faster and cannot jump to another IK branch. Raises ValueError when no seed lands within 3 mm, or
    when the result leaves the bounds (possible only if the start itself is out of bounds and on target).
    With down: axis = the jaw axis to aim for instead of straight down; weights = the orientation weights tried in
    turn until a seed lands within 3 mm (an axis error of 1 rad costs as much as `weight` metres of position error,
    so small weights keep the position and get only as near the axis as the joint limits allow). pin: a joint that
    reaches a limit is held there while the others carry on, instead of the whole step being cut back.
    """
    q0 = np.radians(np.asarray(start_deg, dtype=float))
    lo, hi = np.radians(lo_deg), np.radians(hi_deg)
    target = np.asarray(xyz, dtype=float)
    want = (DOWN if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)) if down else None
    seeds = [q0]
    if multi_seed:
        seeds += [
            np.clip(np.array([q0[0], a, b, c, q0[4]]), lo, hi)
            for a in (-0.8, 0, 0.8)
            for b in (-0.8, 0, 0.8)
            for c in (0, 0.8, 1.4)
        ]
    # Prefer jaws straight down; relax toward position-only when out of reach.
    for w in (weights if down else (0,)):
        results = [_dls(kin, s.copy(), target, want, lo, hi, w, pin) for s in seeds]
        good = [(np.abs(q - q0).sum(), q) for q, cost in results if cost < 0.003]
        if good:
            break
    if not good:
        q = min(results, key=lambda r: r[1])[0]
        T = kin.fk(q)
        raise ValueError(f"IK unreachable: best {T[:3, 3].round(3).tolist()} axis {T[:3, 2].round(2).tolist()}")
    q = min(good, key=lambda g: g[0])[1]
    for name, angle, low, high in zip(JOINTS, q, lo, hi):
        if not low <= angle <= high:
            raise ValueError(
                f"IK {name} {np.degrees(angle):.2f} deg outside [{np.degrees(low):.2f}, {np.degrees(high):.2f}]"
            )
    T = kin.fk(q)
    return IKSolution(np.degrees(q), T[:3, 3].tolist(), T[:3, 2].tolist())
