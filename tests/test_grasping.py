"""Grasps from proposal to pick: the service's contract over real HTTP, what the arm can reach, the pick in simulation.
Run from the repo root (~2 min): .venv\\Scripts\\python.exe -m tests.test_grasping

GraspGenX itself is not here (it needs a GPU): a stand-in planner answers in its place, behind the real service and client.
"""

import asyncio
import base64
import contextlib
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from mcp import ClientSession, StdioServerParameters, stdio_client

import grasping
import vision
from arm import JOINTS, Arm
from calibration import FIELD_OFFSETS_DEG
from graspgen import SO101, GraspGen, GraspGenError, rotation_matrix
from graspgen_service import service
from kinematics import DOWN, rotation, solve_pose
from sim import FIELD_REST_TICKS, BenchScene, GrippableBall, SimBus, sim_rig
from tests.test_arm import DATA, make
from tests.test_server_mcp import ROOT, data, text

TOKEN = "a token for the tests"
BALL = (235.0, -70.0, 15.0)


def field_arm() -> tuple[Arm, SimBus, BenchScene]:
    """The arm with the real one's joint offsets, at rest, and a ball it can pick up."""
    plain, _ = make()
    bus = SimBus(plain.cal, start_ticks=FIELD_REST_TICKS)
    scene = BenchScene(spheres=[(BALL, 15.0, (235, 130, 30))])
    arm = Arm(bus, plain.cal, rig=sim_rig(scene, DATA / "exp23_follower.json", FIELD_OFFSETS_DEG))
    arm.rest_pose_deg = {m: arm.to_deg(m, FIELD_REST_TICKS[m]) for m in JOINTS}
    bus.world = GrippableBall(scene, arm.kin, 0, FIELD_OFFSETS_DEG)
    return arm, bus, scene


def rest(arm: Arm) -> np.ndarray:
    return np.array([arm.rest_pose_deg[m] for m in JOINTS])


def box(centre, size, yaw_deg=0.0, n=4000) -> np.ndarray:
    """Points on a box standing on the bench, on the sides a camera at the simulated one's place sees."""
    rng = np.random.default_rng(0)
    axis, sign = rng.integers(0, 3, n), rng.choice([-1.0, 1.0], n)
    p, normal = rng.uniform(-0.5, 0.5, (n, 3)), np.zeros((n, 3))
    p[np.arange(n), axis], normal[np.arange(n), axis] = 0.5 * sign, sign
    R = rotation([0, 0, 1], np.radians(yaw_deg))
    p = (p * size) @ R.T + [centre[0], centre[1], size[2] / 2]
    return p[((normal @ R.T) * (np.array([620.0, -260.0, 420.0]) - p)).sum(1) > 0]


def ball_points() -> np.ndarray:
    n = np.random.default_rng(0).normal(size=(4000, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    p = n * 15.0 + BALL
    return p[(n * (np.array([620.0, -260.0, 420.0]) - p)).sum(1) > 0]


class StandIn:
    """Answers like GraspGenX: grasps around the points it is given, in metres, good ones among useless ones."""

    def __init__(self):
        self.asked: list[service.GraspRequest] = []

    def metadata(self) -> dict:
        return dict(weights=["official", "so101"], planners={"diffusion": [], "graspmoe": []}, grippers=["robotiq_2f_85"])

    def mesh_points(self, data: bytes, kind: str, scale: float, seed) -> np.ndarray:
        return np.frombuffer(data, np.float32).reshape(-1, 3) * scale

    def plan(self, points, request):
        self.asked.append(request)
        above = [g.hand for g in grasping.top_down(points * 1000.0, 0.0)[:20]]
        under = above[0].copy()
        under[:3, :3] = under[:3, :3] @ rotation([1, 0, 0], np.pi)
        under[:3, 3] = [*points.mean(0)[:2] * 1000.0, -150.0]
        poses = np.array([under, *above])
        poses[:, :3, 3] /= 1000.0
        return poses, np.linspace(0.99, 0.5, len(poses)), ["diff"] * len(poses)


@contextlib.contextmanager
def serving(planner):
    """The real service on a free local port, with `planner` in place of the model."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(service.create_app(planner, TOKEN), port=port, log_level="error"))
    up, startup = threading.Event(), server.startup

    async def started(*a, **kw):
        await startup(*a, **kw)
        up.set()

    server.startup = started
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    assert up.wait(15)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def test_quaternions_survive_the_round_trip() -> None:
    rng = np.random.default_rng(0)
    turns = [rotation(rng.normal(size=3), a) for a in (*rng.uniform(0, np.pi, 50), np.pi)]
    turns += [np.eye(3), *(rotation(axis, np.pi) for axis in np.eye(3))]
    for R in turns:
        np.testing.assert_allclose(rotation_matrix(service.quaternion(R)), R, atol=1e-6)


def test_the_client_gets_the_planner_s_grasps_back_in_millimetres() -> None:
    planner, points = StandIn(), box((240, 0), (30, 30, 30))
    with serving(planner) as url:
        client = GraspGen(url, TOKEN)
        assert client.metadata()["grippers"] == ["robotiq_2f_85"]
        told = client.propose({"a": points, "b": points[:50]}, weights="so101", num_grasps=50, limit=5)
        with tempfile.TemporaryDirectory() as folder:
            part = Path(folder) / "part.stl"
            part.write_bytes((points - [240, 0, 0]).astype(np.float32).tobytes())
            of_part = client.propose_for_part(part, mm_per_unit=1.0, limit=3)
    expect, scores, _ = StandIn().plan(np.round(points / 1000, 5), None)
    assert len(told["a"].poses) == 5 and told["a"].considered == 21 and told["a"].problem is None
    np.testing.assert_allclose(told["a"].poses[:, :3, 3], expect[:5, :3, 3] * 1000, atol=0.1)
    np.testing.assert_allclose(told["a"].poses[:, :3, :3], expect[:5, :3, :3], atol=1e-5)
    np.testing.assert_allclose(told["a"].scores, scores[:5])
    assert len(told["b"].poses) == 0 and "50 points" in told["b"].problem
    assert planner.asked[0].weights == "so101" and planner.asked[0].num_grasps == 50
    np.testing.assert_allclose(planner.asked[0].gripper["extents_open"], SO101["extents_open"])
    np.testing.assert_allclose(of_part.points_mm, points - [240, 0, 0], atol=0.01)


def test_the_service_refuses_strangers_and_nonsense() -> None:
    good = dict(objects=[dict(id="a", points=[[0, 0, 0]] * 200)], gripper=SO101)
    bad = [{}, [], dict(good, objects=[]), dict(good, gripper=None), dict(good, gripper=dict(SO101, extents_open=[0, 1, 1])),
           dict(good, gripper={"extents_open": [1, 1, 1]}), dict(good, weights="other"), dict(good, planner="magic"),
           dict(good, num_grasps=0), dict(good, num_grasps=10**9), dict(good, limit=True), dict(good, surprise=1),
           dict(good, options=dict(moe_unknown=1)), dict(good, planner="diffusion", options=dict(moe_num_yaws=3)),
           dict(good, objects=[dict(id="a", points=[[0, 0]])]), dict(good, objects=good["objects"] * 2),
           dict(good, objects=[dict(id="a", points=[[0, 0, None]] * 200)]),
           dict(good, objects=[dict(id="a", mesh="not base64!", format="stl")]),
           dict(good, objects=[dict(id="a", mesh=base64.b64encode(b"x").decode(), format="exe")])]
    planner = StandIn()
    with serving(planner) as url:
        assert httpx.get(url + "/health").json() == {"status": "ok"}
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert httpx.get(url + "/metadata", headers=headers).status_code == 401
            assert httpx.post(url + "/grasps", json=good, headers=headers).status_code == 401
        signed = {"Authorization": f"Bearer {TOKEN}"}
        for body in bad:
            reply = httpx.post(url + "/grasps", json=body, headers=signed)
            assert reply.status_code == 400 and reply.json()["error"], (body, reply.status_code, reply.text[:200])
        assert httpx.post(url + "/grasps", content=b"{", headers=signed).status_code == 400
        assert httpx.post(url + "/grasps", content=b" " * (service.MAX_BODY + 1), headers=signed).status_code == 413
        try:
            GraspGen(url, "wrong").metadata()
        except GraspGenError as e:
            assert "token" in str(e)
        else:
            raise AssertionError("a wrong token was accepted")
    assert planner.asked == [], "a refused request reached the model"
    for call in (lambda: service.create_app(planner, "short"), lambda: GraspGen("http://example.com", TOKEN)):
        try:
            call()
        except (ValueError, GraspGenError):
            continue
        raise AssertionError("a short token, or plain http to another machine, was accepted")


def test_a_pose_the_arm_can_take_is_found_and_others_say_how_far_off() -> None:
    arm, *_ = field_arm()
    lo, hi, start = arm.lo_deg + arm.offsets, arm.hi_deg + arm.offsets, rest(arm) + arm.offsets
    rng, solved = np.random.default_rng(0), 0
    for _ in range(40):
        s = solve_pose(arm.kin, start, arm.kin.fk(np.radians(rng.uniform(lo + 3, hi - 3))), lo, hi)
        assert (s.joints_deg >= lo - 1e-6).all() and (s.joints_deg <= hi + 1e-6).all()
        solved += s.off_mm < 1 and s.aim_off_deg < 1 and s.twist_off_deg < 1
    assert solved >= 34, f"only {solved} of 40 poses that the arm can take were found"
    sideways = np.eye(4)
    sideways[:3, :3] = np.column_stack([[0.0, 0, 1], [1.0, 0, 0], [0.0, 1, 0]])  # jaws across the arm's own plane
    sideways[:3, 3] = [0.25, 0.0, 0.05]
    s = solve_pose(arm.kin, start, sideways, lo, hi)
    assert s.aim_off_deg > 45, "five joints cannot point the jaws across the arm"


def test_only_grasps_the_arm_can_carry_out_are_offered() -> None:
    arm, *_ = field_arm()
    cube = box((240, 0), (30, 30, 30), 20)

    def offered(points, others=()):
        return grasping.rank(arm, grasping.top_down(points, arm.bench_z), points, list(others), rest(arm))

    for points in (cube, box((330, 40), (30, 30, 30), 50), box((250, -60), (20, 80, 25), 55), ball_points()):
        ranked = offered(points)
        assert ranked.good, ranked.refused
        for g in ranked.good:
            end = arm.tcp(g.way_in[-1])[0]
            wanted = (g.hand @ grasping.tcp_in_hand(arm.kin))[:3, 3]
            assert np.linalg.norm(end - wanted) < 12 and g.aim_off_deg <= grasping.MAX_OFF_DEG
            heights = [arm.tcp(q)[0][2] for q in g.way_in]
            assert heights[0] > heights[-1] + 25, "the way in does not come down on the object"
    assert not grasping.top_down(box((240, 0), (60, 60, 12)), arm.bench_z), "60 mm does not fit the jaws"
    assert offered(box((480, 0), (30, 30, 30))).refused.get("out of reach")
    walls = [box((240, 32), (90, 8, 60)), box((240, -32), (90, 8, 60)), box((205, 0), (8, 60, 60)), box((275, 0), (8, 60, 60))]
    boxed_in = offered(cube, walls)
    assert not boxed_in.good and any("another object" in why or "in the way" in why for why in boxed_in.refused), boxed_in


def test_useless_proposals_are_left_out_with_the_reason() -> None:
    arm, *_ = field_arm()
    cube = box((240, 0), (30, 30, 30))
    good = grasping.top_down(cube, arm.bench_z)[0].hand

    def why(hand) -> str:
        return grasping.plan(arm, grasping.Grasp(hand, 1.0, "diff"), cube, [], rest(arm)) or ""

    beside, low, from_below = good.copy(), good.copy(), good.copy()
    beside[:3, 3] += good[:3, 1] * 80
    low[2, 3] -= 40
    from_below[:3, :3] = good[:3, :3] @ rotation([1, 0, 0], np.pi)
    from_below[:3, 3] = [240, 0, -150]
    assert why(beside) == "nothing between the jaws" and why(low) == "the hand would touch the bench"
    assert "bench" in why(from_below) and why(good) == ""
    a_little_low = good.copy()
    a_little_low[2, 3] -= 15
    assert why(a_little_low) == "" and good[2, 3] - 10 < a_little_low[2, 3], "it was not backed out of the bench"
    ranked = grasping.rank(arm, [grasping.Grasp(from_below, 1.0, "diff"), grasping.Grasp(good, 0.5, "diff")], cube, [], rest(arm))
    assert [g.score for g in ranked.good] == [0.5] and ranked.refused == {"from another direction than asked": 1}


def test_better_scored_grasps_from_the_side_do_not_crowd_out_the_ones_the_arm_can_do() -> None:
    arm, *_ = field_arm()
    cube = box((240, 0), (30, 30, 30))
    good = grasping.Grasp(grasping.top_down(cube, arm.bench_z)[0].hand, 0.1, "diff")
    aside = []
    for lean in np.linspace(25, 45, 150):  # about base x: out of the only plane the jaws can lean in
        approach = rotation([1, 0, 0], np.radians(lean)) @ DOWN
        aside.append(grasping.Grasp(grasping._hand_pose([240, 0, 14], approach, np.array([1.0, 0, 0]), 0.0), 0.9, "diff"))
    ranked = grasping.rank(arm, [*aside, good], cube, [], rest(arm))
    assert ranked.refused == {grasping.CANNOT_AIM: 150}, "they must fail on the arm, not on the object or the bench"
    assert ranked.good == [good]


def test_the_image_tells_whether_an_object_is_still_there() -> None:
    scene = BenchScene(spheres=[(BALL, 15.0, (235, 130, 30))])
    rgb, depth = scene.render()
    objects, _ = vision.find_objects(rgb, depth, scene.K)
    ball = min(objects, key=lambda o: o.height_mm)
    assert vision.still_there(depth, scene.K, ball.points) > 0.95
    scene.spheres = [((BALL[0] + 40, BALL[1], 15.0), 15.0, (235, 130, 30))]
    assert vision.still_there(scene.render()[1], scene.K, ball.points) < 0.3
    towards_camera = np.array([620.0, -260.0, 420.0]) - BALL
    in_front = tuple(np.array(BALL) + towards_camera * 0.3)
    scene.spheres = [(BALL, 15.0, (235, 130, 30)), (in_front, 40.0, (90, 90, 90))]
    assert vision.still_there(scene.render()[1], scene.K, ball.points) is None


def best(arm: Arm) -> grasping.Grasp:
    return grasping.rank(arm, grasping.top_down(ball_points(), arm.bench_z), ball_points(), [], rest(arm)).good[0]


def test_a_pick_lifts_the_ball_and_says_so_only_then() -> None:
    arm, bus, scene = field_arm()
    done = grasping.pick(arm, best(arm), 40)
    height = scene.spheres[0][0][2]
    print(f"  {done.status}: ball lifted from 15 to {height:.0f} mm, stages {done.stages}")
    assert done.status == "lifted" and height > 45 and done.lift_mm > 30, done
    arm.set_gripper(100, speed_dps=60)
    assert scene.spheres[0][0][2] == 15.0

    bus.world = None  # somebody took the ball away
    bus.grip_stall = None
    arm.park(speed_dps=40)
    gone = grasping.pick(arm, best(arm), 40)
    assert gone.status == "missed" and "nothing" in gone.note, gone
    arm.disconnect()


def test_a_stop_during_a_pick_ends_it_there() -> None:
    arm, bus, _ = field_arm()
    grasp, through = best(arm), arm.move_through

    def stopping(waypoints, speed):
        if waypoints is grasp.way_in:
            threading.Timer(0.5, arm.stop).start()
        return through(waypoints, speed)

    arm.move_through = stopping
    done = grasping.pick(arm, grasp, 20)
    assert (done.status, done.stage) == ("stopped", "way_in") and set(done.stages) == {"open", "way", "way_in"}, done
    held = dict(bus.pos)
    arm.state()
    assert max(abs(bus.pos[m] - held[m]) for m in held) < 2
    arm.disconnect()


async def agent_picks_the_ball(url: str) -> None:
    env = dict(os.environ, GRASPGEN_URL=url, GRASPGEN_TOKEN=TOKEN)
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py"), "--sim"], cwd=str(ROOT), env=env)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        async def ask(name, **args):
            return data(await session.call_tool(name, args))

        async def refused(name, **args) -> str:
            result = await session.call_tool(name, args)
            assert result.is_error, (name, args)
            return text(result)

        status = await ask("grasp_planner_status")
        assert status["graspgenx"] == "ready" and status["weights"] == ["official", "so101"], status
        assert "find_objects" in await refused("propose_grasps", object_id=0)
        objects = (await ask("find_objects"))["objects"]
        ball = min(objects, key=lambda o: o["height_mm"])
        assert "ids 0 to" in await refused("propose_grasps", object_id=99)
        told = await ask("propose_grasps", object_id=ball["id"], limit=3)
        assert len(told["grasps"]) == 3 and told["refused"]["from another direction than asked"] == 1, told
        assert (await ask("arm_status"))["torque"]["shoulder_pan"] == 0, "proposing grasps moved the arm"
        assert "parts folder" in await refused("propose_part_grasps", model="../server.py", x_mm=0, y_mm=0, z_mm=0)
        there = await ask("check_pose", x_mm=235, y_mm=-70, z_mm=15)
        nowhere = await ask("check_pose", x_mm=500, y_mm=0, z_mm=50)
        assert there["reachable"] and not nowhere["reachable"] and nowhere["problem"] == "out of reach", (there, nowhere)
        done = await ask("execute_grasp", grasp_id=told["grasps"][0]["id"], speed_deg_s=30)
        print(f"  through MCP: {done['status']}, lifted {done['lift_mm']} mm")
        assert done["status"] == "lifted", done
        left = (await ask("find_objects"))["objects"]
        assert all(o["height_mm"] > 40 for o in left), "the ball is still seen on the bench"
        assert "no grasp" in await refused("execute_grasp", grasp_id=told["grasps"][0]["id"])


def test_an_agent_picks_the_ball_with_the_service_s_grasps() -> None:
    with serving(StandIn()) as url:
        asyncio.run(agent_picks_the_ball(url))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
