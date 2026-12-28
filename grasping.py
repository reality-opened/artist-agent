"""From proposed grasps to one the SO-101 can carry out: a plain top-down rule, what the arm can reach, the pick itself.

A grasp is a pose of the hand: the gripper frame GraspGenX uses (graspgen.py), +Z the way the fingers point, +X the way
the jaws close, base frame, mm. GraspGenX proposes grasps from every side, also flat along the bench or from under it,
and knows neither this arm's five joints nor the bench. So a proposal only counts once it has passed `plan`: something is
between the jaws, no jaw comes down on the object or a neighbour, the arm gets there with the jaws turned as asked to
within MAX_OFF_DEG, and so does the straight way in.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

import vision
from arm import JOINTS, Arm, LimitError
from graspgen import SO101_FRAME_IN_GRIPPER_LINK_MM
from kinematics import DOWN, Kinematics, PoseSolution, angle_deg

# The real jaws in the hand frame (mm): the fixed jaw's face at x = -35, the moving jaw at most JAW_GAP_MM from it, the
# tips at z = 184. The gap at 100 % opening is an estimate (a wheel of about 6 cm just did not fit, 2026-10-16), less than
# the 70 mm GraspGenX is told, which is the jaw at 1.0 rad. Boxes stand in for the jaws and the body behind them.
FIXED_JAW_X, JAW_GAP_MM, TIP_Z, PAD_FROM_Z = -35.0, 55.0, 184.0, 118.0
MOVING_JAW_X = FIXED_JAW_X + JAW_GAP_MM
SOLID = (((FIXED_JAW_X - 12, -12, 100), (FIXED_JAW_X, 12, TIP_Z)), ((MOVING_JAW_X, -12, 100), (MOVING_JAW_X + 20, 12, TIP_Z)),
         ((-45, -35, 40), (45, 35, 100)))
CORNERS = np.array([[x, y, TIP_Z] for x in (FIXED_JAW_X - 6, MOVING_JAW_X + 6) for y in (-9, 9)]  # the tips, then the body
                   + [[x, y, z] for x in (-45, 45) for y in (-35, 35) for z in (40, 100)])
JAW_ROOM_MM = 4.0  # between the open jaws and the object on either side
MAX_BACK_OFF_MM = 20.0  # how much shallower than proposed a grasp may be to clear the bench
MIN_BETWEEN, MAX_TOUCHING = 10, 5  # depth points: fewer between the jaws is nothing, more inside a jaw is a collision
MAX_OFF_DEG = 12.0  # aim and twist, each: what the pads and an object's own turning are taken to forgive
# The way in is a straight line for the tips. High over the bench the wrist cannot point the jaws straight down (arm.py), so
# the jaws may lean by up to LEAN_DEG at its start and straighten on the way.
STANDOFF_MM, STEP_MM, MAX_STEP_DEG, LEAN_DEG = 60.0, 15.0, 30.0, 45.0
WAY_CLEAR_MM = 25.0  # the hand keeps this far from every seen object until the way in starts
TIP_ABOVE_BENCH_MM, HAND_ABOVE_BENCH_MM = 10.0, 3.0  # the TCP, and the lowest corner of the open hand
CANNOT_AIM = "the jaws cannot point that way there"
SLIPPED_PCT = 4.0  # jaws that close by more than this during the lift have lost the object


@dataclass
class Grasp:
    hand: np.ndarray
    score: float
    made_by: str  # diff, obb (GraspGenX's two generators) or top_down
    width_mm: float | None = None  # the object between the jaws
    aim_off_deg: float | None = None
    twist_off_deg: float | None = None
    way: list = field(default_factory=list)  # joint readings to the start of the way in
    way_in: list = field(default_factory=list)  # and from there to the grasp
    problem: str | None = None  # why the arm cannot do it

    @property
    def approach(self) -> np.ndarray:
        return self.hand[:3, 2]


@dataclass
class PickReceipt:
    """status: lifted (still held after the lift) | dropped (held, then lost on the way up) | missed (the jaws closed on
    nothing) | the failing motion's own status, with the arm left where that stage ended."""

    status: str
    stage: str  # open | way | way_in | close | lift
    note: str
    stages: dict[str, str]  # each motion's status
    opening_pct: float | None  # of the jaws once they held
    lift_mm: float | None


def tcp_in_hand(kin: Kinematics) -> np.ndarray:
    """The arm's TCP frame (gripper_frame_link) seen from the hand frame, mm."""
    T = kin.by_child["gripper_frame_link"]["origin"].copy()
    T[:3, 3] *= 1000.0
    return np.linalg.inv(SO101_FRAME_IN_GRIPPER_LINK_MM) @ T


def _hand_pose(tip, approach, close, tip_x: float) -> np.ndarray:
    """The hand whose tips reach `tip` with the object `tip_x` along the closing direction from the middle of the gap."""
    z = np.asarray(approach, float) / np.linalg.norm(approach)
    x = close - (close @ z) * z
    x /= np.linalg.norm(x)
    hand = np.eye(4)
    hand[:3, 0], hand[:3, 1], hand[:3, 2] = x, np.cross(z, x), z
    hand[:3, 3] = np.asarray(tip, float) - hand[:3, :3] @ np.array([tip_x, 0.0, TIP_Z])
    return hand


def _lowest_mm(hand) -> float:
    return float((CORNERS @ hand[:3, :3].T + hand[:3, 3])[:, 2].min())


def top_down(points_mm, bench_z_mm: float) -> list[Grasp]:
    """The plain rule to compare GraspGenX with, needing no GPU: close across the object's narrow side, from straight
    above where the arm can and leaning outward from the base by up to 60 deg where it cannot. The object goes next to the
    fixed jaw, which does not move, so that closing does not push it away."""
    points = np.asarray(points_mm, float)
    low, high = np.percentile(points[:, 2], 2), np.percentile(points[:, 2], 98)
    tip_z = max(bench_z_mm + TIP_ABOVE_BENCH_MM, (min(low, bench_z_mm + 5) + high) / 2 - 10, high - 60)
    out = []
    sides = [np.array([np.cos(a), np.sin(a), 0.0]) for a in np.radians(np.arange(0, 180, 15))]
    spans = [np.percentile(points @ side, (2, 98)) for side in sides]
    widths = np.array([b - a for a, b in spans])
    long_axis = int(np.argmax(widths))
    centre = np.linalg.lstsq(np.array([sides[k][:2] for k in (long_axis, (long_axis + 6) % 12)]),
                             np.array([np.mean(spans[k]) for k in (long_axis, (long_axis + 6) % 12)]), rcond=None)[0]
    outward = np.r_[centre, 0.0] / max(np.linalg.norm(centre), 1e-9)
    for side, width in zip(sides, widths):
        if width > JAW_GAP_MM - 2 * JAW_ROOM_MM:
            continue
        for tilt in (0, 20, 40, 60):
            approach = np.cos(np.radians(tilt)) * DOWN + np.sin(np.radians(tilt)) * outward
            for close in (side, -side):
                hand = _hand_pose([*centre, tip_z], approach, close, FIXED_JAW_X + JAW_ROOM_MM + width / 2)
                hand[2, 3] += max(0.0, bench_z_mm + HAND_ABOVE_BENCH_MM + 1 - _lowest_mm(hand))  # a leaning jaw
                out.append(Grasp(hand, round(1.0 - tilt / 180 - (width - widths.min()) / (2 * JAW_GAP_MM), 3), "top_down"))
    return sorted(out, key=lambda g: -g.score)


def _inside(local, box) -> int:
    return int(((local > box[0]) & (local < box[1])).all(1).sum())


def _fit(grasp: Grasp, points, bench_z_mm: float) -> str | None:
    """Shift the hand by what GraspGenX does not know, and measure what is between the jaws then: back out until it clears
    the bench, and along the closing direction when the object fits but sits too near one jaw, for the real gap is
    narrower than the one GraspGenX places."""
    R = grasp.hand[:3, :3]
    into_bench = bench_z_mm + HAND_ABOVE_BENCH_MM + 0.5 - _lowest_mm(grasp.hand)
    if 0 < into_bench <= -MAX_BACK_OFF_MM * R[2, 2]:
        grasp.hand[:3, 3] += R[:, 2] * into_bench / R[2, 2]
    local = (points - grasp.hand[:3, 3]) @ R
    pad = local[(np.abs(local[:, 1]) < 9) & (local[:, 2] > PAD_FROM_Z) & (local[:, 2] < TIP_Z) & (np.abs(local[:, 0]) < 60)]
    if len(pad) < MIN_BETWEEN:
        return "nothing between the jaws"
    left, right = np.percentile(pad[:, 0], (1, 99))
    grasp.width_mm = round(float(right - left), 1)
    if right - left > JAW_GAP_MM - 2 * JAW_ROOM_MM:
        return "too wide for the jaws"
    slide = min(0.0, left - FIXED_JAW_X - JAW_ROOM_MM) + max(0.0, right - MOVING_JAW_X + JAW_ROOM_MM)
    grasp.hand[:3, 3] += R[:, 0] * slide
    return None


def _hand_hits(hand, points, others, bench_z_mm: float) -> str | None:
    R, at = hand[:3, :3], hand[:3, 3]
    if _lowest_mm(hand) < bench_z_mm + HAND_ABOVE_BENCH_MM:
        return "the hand would touch the bench"
    for cloud, what in [(points, "the object"), *((other, "another object") for other in others)]:
        if any(_inside((cloud - at) @ R, box) > MAX_TOUCHING for box in SOLID):
            return f"a jaw or the hand would hit {what}"
    return None


def _way_blocked(arm: Arm, waypoints, start_deg, clouds) -> bool:
    before = np.asarray(start_deg, float)
    for q in waypoints:
        for f in np.linspace(0, 1, 12)[1:]:
            wrist, tcp = arm.link_points(before + (q - before) * f)[-2:]
            if any((vision.segment_distance(c, wrist, tcp) < WAY_CLEAR_MM).any() for c in clouds if len(c)):
                return True
        before = q
    return False


def plan(arm: Arm, grasp: Grasp, points, others, start_deg) -> str | None:
    """Fill in how the arm carries the grasp out from the joint readings start_deg, without moving; the problem if it
    cannot (also kept in grasp.problem)."""
    grasp.problem = _plan(arm, grasp, np.asarray(points, float), others, np.asarray(start_deg, float))
    return grasp.problem


def _plan(arm: Arm, grasp: Grasp, points, others, start) -> str | None:
    if problem := _fit(grasp, points, arm.bench_z) or _hand_hits(grasp.hand, points, others, arm.bench_z):
        return problem
    if _sideways_deg(arm, grasp.hand) > MAX_OFF_DEG + 3:
        return CANNOT_AIM
    reach = arm.reach(grasp.hand @ tcp_in_hand(arm.kin), start, _between_tips(arm.kin))
    grasp.aim_off_deg, grasp.twist_off_deg = round(reach.aim_off_deg, 1), round(reach.twist_off_deg, 1)
    if problem := reach_problem(reach):
        return problem
    hand = _hand_at(arm, reach.joints_deg)  # as the arm really gets it, up to MAX_OFF_DEG from the proposal
    if problem := _hand_hits(hand, points, others, arm.bench_z):
        return problem
    local = (points - hand[:3, 3]) @ hand[:3, :3]
    depth = TIP_Z - local[(np.abs(local[:, 0]) < 60) & (np.abs(local[:, 1]) < 45), 2].min()
    q, way_in, back = reach.joints_deg, [reach.joints_deg - arm.offsets], 0.0
    while back < max(STANDOFF_MM, depth + WAY_CLEAR_MM + 5):
        back += STEP_MM
        behind = hand.copy()
        behind[:3, 3] -= hand[:3, 2] * back
        step = arm.reach(behind @ tcp_in_hand(arm.kin), q - arm.offsets, _between_tips(arm.kin), search=False)
        if step.off_mm > 3.0 or max(step.aim_off_deg, step.twist_off_deg) > LEAN_DEG \
                or np.abs(step.joints_deg - q).max() > MAX_STEP_DEG:
            return "no straight way in"
        q = step.joints_deg
        if _hand_hits(_hand_at(arm, q), points, others, arm.bench_z):
            return "the hand would hit something on the straight way in"
        way_in.append(q - arm.offsets)
    way_in.reverse()
    ways = [[way_in[0]]]
    if arm.rest_pose_deg:
        ways.append([np.array([arm.rest_pose_deg[m] for m in JOINTS]), way_in[0]])
    try:
        arm.check_through(way_in, "the way in")
        way = next((w for w in ways if not _way_blocked(arm, w, start, [points, *others])), None)
        if way is None:
            return "an object is in the way there"
        arm.check_through(way, "the way there", start)
    except LimitError as e:
        return limit_problem(e)
    grasp.way, grasp.way_in = way, way_in
    return None


def limit_problem(e: LimitError) -> str:
    """The arm's refusal without its numbers, so that equal ones count together."""
    if "bench" in str(e):
        return "the arm would come too close to the bench"
    return "the shoulder could not lift the arm out there" if "shoulder holding" in str(e) else str(e)


def _sideways_deg(arm: Arm, hand) -> float:
    """How far the jaws would have to point out of the vertical plane through the shoulder's pan axis and their tips, the
    only plane they can lean in. Tells without solving anything that most sideways proposals are out of the question."""
    pan_axis = arm.kin.tool_and_axes(np.zeros(len(JOINTS)))[1][0] * 1000.0
    tip = hand[:3, :3] @ [0.0, 0.0, TIP_Z] + hand[:3, 3]
    across = np.cross([0.0, 0.0, 1.0], tip - pan_axis)
    return float(np.degrees(np.arcsin(min(1.0, abs(hand[:3, 2] @ across) / max(np.linalg.norm(across), 1e-9)))))


def _hand_at(arm: Arm, model_deg) -> np.ndarray:
    tcp = arm.kin.fk(np.radians(model_deg))
    tcp[:3, 3] *= 1000.0
    return tcp @ np.linalg.inv(tcp_in_hand(arm.kin))


def _between_tips(kin: Kinematics) -> tuple[float, float, float]:
    """The middle between the jaw tips in the TCP frame, m: where a grasp has to be right."""
    at = np.linalg.inv(tcp_in_hand(kin)) @ np.array([0.0, 0.0, TIP_Z - 10, 1.0])
    return tuple(at[:3] / 1000.0)


def reach_tips(arm: Arm, tip_mm, approach, close, start_deg) -> PoseSolution:
    """How near the arm puts the point between its jaw tips to tip_mm with the jaws turned that way."""
    hand = _hand_pose(tip_mm, approach, close, 0.0)
    hand[:3, 3] += hand[:3, 2] * 10.0  # _between_tips lies 10 mm behind the tips
    return arm.reach(hand @ tcp_in_hand(arm.kin), start_deg, _between_tips(arm.kin))


def reach_problem(reach: PoseSolution) -> str | None:
    if reach.off_mm > 3.0:
        return "out of reach"
    if reach.aim_off_deg > MAX_OFF_DEG:
        return CANNOT_AIM
    if reach.twist_off_deg > MAX_OFF_DEG:
        return "the wrist cannot turn the jaws that way there"
    return None


@dataclass
class Ranked:
    good: list[Grasp]  # best score first
    refused: dict[str, int]  # problem -> how many
    not_tried: int  # left when there were enough good ones, or no time
    nearest_angle_deg: float | None  # of all proposals to the approach asked for


def rank(arm: Arm, grasps: list[Grasp], points, others, start_deg, approach=DOWN, max_angle_deg: float = 75.0,
         limit: int = 5, max_tries: int = 60) -> Ranked:
    """The best-scored grasps within max_angle_deg of `approach` that the arm can carry out."""
    angles = [angle_deg(g.approach, approach) for g in grasps]
    good, refused, tried = [], Counter(), 0
    queue = sorted((g for g, a in zip(grasps, angles) if a <= max_angle_deg), key=lambda g: -g.score)
    if len(queue) < len(grasps):
        refused["from another direction than asked"] = len(grasps) - len(queue)
    while queue and len(good) < limit and tried < max_tries:
        grasp = queue.pop(0)
        if problem := plan(arm, grasp, points, others, start_deg):
            refused[problem] += 1
            tried += grasp.aim_off_deg is not None  # only solving for the arm takes time
        else:
            good.append(grasp)
    return Ranked(good, dict(refused), len(queue), min(angles, default=None))


def pick(arm: Arm, grasp: Grasp, speed_dps: float = 15.0) -> PickReceipt:
    """Carry out a planned grasp: open the jaws, go there, straight in, close, straight back out, check the grip. Stops
    at the first motion that does not end where it should and leaves the arm there."""
    stages: dict[str, str] = {}

    def ended(stage: str, note: str, status: str | None = None, opening=None, lift=None) -> PickReceipt:
        return PickReceipt(status or stages[stage], stage, note, stages, opening, lift)

    def moved(stage: str, receipt) -> bool:
        stages[stage] = receipt.status
        return receipt.status in ("reached", "settled")

    opened = arm.set_gripper(100.0)
    if not moved("open", opened):
        return ended("open", f"the jaws did not open: {opened.notes}")
    way = arm.move_through(grasp.way, speed_dps)
    if not moved("way", way):
        return ended("way", f"the arm did not get to the start of the way in: {way.blocked or ''} {way.notes}")
    way_in = arm.move_through(grasp.way_in, min(speed_dps, 10.0))
    if not moved("way_in", way_in):
        return ended("way_in", f"the way in ended early: {way_in.blocked or ''} {way_in.notes}")
    low = arm.tcp_now()
    closed = arm.grasp()
    stages["close"] = closed.move.status
    if arm.halted:
        return ended("close", closed.reason, "stopped")
    out = arm.move_through(grasp.way_in[::-1], min(speed_dps, 10.0))
    if not moved("lift", out):
        return ended("lift", f"the lift ended early: {out.blocked or ''} {out.notes}", opening=closed.opening_pct)
    lift, opening = round(float(arm.tcp_now()[2] - low[2]), 1), round(arm.joints_now()[1], 1)
    if not closed.held:
        return ended("close", closed.reason, "missed", opening, lift)
    if opening < closed.opening_pct - SLIPPED_PCT:
        return ended("lift", f"the jaws closed from {closed.opening_pct} to {opening} % on the way up", "dropped", opening, lift)
    return ended("lift", "held after the lift; look() to see that it is the right object", "lifted", opening, lift)
