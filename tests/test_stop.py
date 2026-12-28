"""The software stop on the simulated bus: it ends the motion where it is, stays on, and only a person clears it.
Run from the repo root (~60 s, motions run in real time): .venv\\Scripts\\python.exe -m tests.test_stop

The cases of a stop inside a marker probe, an adoption and a calibration come from the December 2026 review
(openreality-evals, candidates/artist-agent/01-stop.patch).
"""

import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from arm import GRIPPER, LEASH, Arm, HaltedError
from calibration import recalibrate_camera
from servo import identify_marker
from sim import SimBus
from stop_latch import StopLatch
from tests.test_arm import ELBOW_CLEAR, make

ROOT = Path(__file__).resolve().parent.parent


def refused(motion) -> str:
    try:
        motion()
    except HaltedError as e:
        return str(e)
    raise AssertionError("a motion was accepted while the arm is stopped")


def when_moved(bus: SimBus, motor: str, ticks: float) -> threading.Event:
    """Set once the joint has travelled `ticks` from where it is now."""
    start, moved, write = bus.pos[motor], threading.Event(), bus.sync_write

    def watch(name, values, **kw):
        write(name, values, **kw)
        if abs(bus.pos[motor] - start) >= ticks:
            moved.set()

    bus.sync_write = watch
    return moved


def positions_for(bus: SimBus, seconds: float) -> list[dict[str, float]]:
    seen, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        bus.sync_read("Present_Position", normalize=False)
        seen.append(dict(bus.pos))
    return seen


def stopped_mid_move(joint: str, delta_deg: float, speed_dps: float, sag: float = 0.0, servo_speed: float = 1500.0):
    """A joint already carrying its load, stopped on the way: (arm, bus, stop reply, receipt, position when stop was
    called, position when it answered)."""
    arm, bus = make(start_ticks=ELBOW_CLEAR)
    bus.sag[joint] = sag
    start = arm.state().joints_deg[joint]
    assert arm.move_joints({joint: start - 1}, speed_dps=20).status in ("reached", "settled")
    bus.speed = servo_speed
    moved = when_moved(bus, joint, 40)
    with ThreadPoolExecutor(1) as pool:
        motion = pool.submit(arm.move_joints, {joint: start + delta_deg}, speed_dps)
        assert moved.wait(5), "the simulated joint did not get going"
        at_call = bus.pos[joint]
        reply = arm.stop()
        at_reply = bus.pos[joint]
        receipt = motion.result(5)
    return arm, bus, reply, receipt, at_call, at_reply


def test_a_stopped_joint_comes_to_rest_without_travelling_on_or_dropping_its_load() -> None:
    cases = [  # joint, deg, deg/s, gravity (ticks below the goal), servo speed (ticks/s)
        ("shoulder_pan", 40, 10, 0, 1500), ("shoulder_pan", -40, 40, 0, 1500), ("shoulder_pan", 40, 40, 0, 100),
        ("elbow_flex", -30, 10, 50, 1500), ("elbow_flex", -30, 30, 50, 1500), ("elbow_flex", -30, 30, 50, 100),
        ("elbow_flex", -30, 10, -50, 1500), ("elbow_flex", -30, 30, -50, 1500), ("wrist_flex", -30, 30, 30, 1500)]
    for joint, delta, speed, sag, servo in cases:
        arm, bus, reply, receipt, at_call, at_reply = stopped_mid_move(joint, delta, speed, sag, servo)
        case = f"{joint} {delta:+} deg at {speed} deg/s, load {sag}, servo {servo}"
        assert reply["status"] == "held" and receipt.status == "stopped", (case, reply, receipt)
        after = [p[joint] for p in positions_for(bus, 0.5)]
        coast, drift = abs(at_reply - at_call), max(abs(p - at_reply) for p in after)
        print(f"  {case}: {coast:.0f} ticks until the reply, {drift:.1f} after it")
        assert drift < 2, f"{case}: still moving after stop() said it holds"
        assert coast <= 30, f"{case}: went on for {coast:.0f} ticks"
        assert abs(receipt.final[joint] - arm.to_deg(joint, bus.pos[joint])) < 0.3, "the receipt is not where it stopped"
        arm.disconnect()


def test_a_stop_lets_go_of_whatever_blocks_the_joint() -> None:
    arm, bus = make()
    start = bus.pos["shoulder_pan"]
    bus.blocks["shoulder_pan"] = (-float("inf"), start + 45)  # a hand
    moved = when_moved(bus, "shoulder_pan", 45)
    pushing, write = threading.Event(), bus.sync_write

    def watch(name, values, **kw):
        write(name, values, **kw)
        if moved.is_set() and bus.reg["Goal_Position"]["shoulder_pan"] - bus.pos["shoulder_pan"] >= 50:
            pushing.set()

    bus.sync_write = watch
    with ThreadPoolExecutor(1) as pool:
        motion = pool.submit(arm.move_joints, {"shoulder_pan": arm.to_deg("shoulder_pan", start + 500)}, 15)
        assert pushing.wait(5), "the joint never pushed against the hand"
        assert arm.stop()["status"] == "held"
        assert motion.result(5).status == "stopped"
    lead = bus.reg["Goal_Position"]["shoulder_pan"] - bus.pos["shoulder_pan"]
    assert abs(lead) <= 2, f"still pushing at the hand with {lead:.0f} ticks of lead"
    arm.disconnect()


def test_a_stop_keeps_the_grip_and_refuses_everything_but_reads_and_release() -> None:
    arm, bus = make()
    arm.set_gripper(90.0, speed_dps=60)
    bus.grip_stall = 820
    assert arm.grasp().held
    grip = bus.reg["Goal_Position"][GRIPPER]
    pan = arm.state().joints_deg["shoulder_pan"]
    moved = when_moved(bus, "shoulder_pan", 20)
    with ThreadPoolExecutor(1) as pool:
        motion = pool.submit(arm.move_joints, {"shoulder_pan": pan + 40}, 10)
        assert moved.wait(5)
        assert arm.stop()["status"] == "held"
        assert motion.result(5).status == "stopped"
    assert bus.reg["Goal_Position"][GRIPPER] == grip, "stopping the arm loosened the jaws"
    arm.rest_pose_deg = {"shoulder_pan": pan}
    writes = len(bus.writes)
    assert arm.stop()["status"] == "idle"
    for motion in (lambda: arm.move_joints({"shoulder_pan": pan}), lambda: arm.move_to(arm.tcp_now()),
                   lambda: arm.move_by([0, 0, 5]), lambda: arm.set_gripper(30), arm.grasp, arm.park):
        assert "a person" in refused(motion)
    assert arm.state().halted.startswith("stop was called") and len(bus.writes) == writes
    assert arm.release("all", confirm=True)["status"] == "released"
    assert not any(arm.state().torque.values()) and arm.halted
    arm.disconnect()


def test_a_stop_before_the_first_goal_leaves_the_arm_untouched() -> None:
    for held_up_in in ("planning", "adoption"):
        arm, bus = make()
        pan = arm.state().joints_deg["shoulder_pan"]
        waiting, go_on = threading.Event(), threading.Event()

        def hold_up(call):
            def wrapped(*a, **kw):
                waiting.set()
                assert go_on.wait(5)
                return call(*a, **kw)
            return wrapped

        if held_up_in == "planning":
            arm._check_poses = hold_up(arm._check_poses)
        else:
            arm._adopt = hold_up(arm._adopt)
        with ThreadPoolExecutor(2) as pool:
            motion = pool.submit(arm.move_joints, {"shoulder_pan": pan + 20})
            assert waiting.wait(5)
            latched, latch = threading.Event(), arm.latch.set
            arm.latch.set = lambda why: (latch(why), latched.set())[0]
            stop = pool.submit(arm.stop)
            assert latched.wait(5)
            go_on.set()
            assert stop.result(5)["status"] in ("idle", "held")
            assert motion.result(5).status == "stopped"
        assert bus.writes == [], f"stopped while in {held_up_in}, yet the bus was written to"
        arm.disconnect()


def test_a_stopped_marker_probe_does_not_go_back_down() -> None:
    arm, bus = make()
    moved = when_moved(bus, "shoulder_lift", 5)
    with ThreadPoolExecutor(1) as pool:
        probe = pool.submit(identify_marker, arm, lambda: [[100, 200, 500]])
        assert moved.wait(5)
        assert arm.stop()["status"] == "held"
        writes = len(bus.writes)
        assert probe.result(5) is None
    assert len(bus.writes) == writes
    arm.disconnect()

    arm, bus = make()
    looks = []

    def look():
        looks.append(len(bus.writes))
        if len(looks) == 2:  # between the two legs
            arm.stop()
        return [[100, 200, 500 + 15 * len(looks)]]

    refused(lambda: identify_marker(arm, look))
    assert len(bus.writes) == looks[1], "the probe went on after a stop between its legs"
    arm.disconnect()


def test_a_stopped_calibration_does_not_drive_home() -> None:
    arm, bus = make()
    writes = []

    def look(_prior):
        if writes or bus.writes:
            arm.stop()
            writes.append(len(bus.writes))
        return [100, 200, 500]

    refused(lambda: recalibrate_camera(arm, look, lambda: None, "sim", "sim", poses=[{"shoulder_pan": 5}], speed_dps=40))
    assert writes and len(bus.writes) == writes[0]
    arm.disconnect()


def test_the_stop_file_outlives_the_server_and_only_clearing_it_frees_the_arm() -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "state" / "arm.stop.json"
        plain, bus = make()
        first = Arm(bus, plain.cal, latch=StopLatch(path))
        assert not path.exists() and not first.halted
        assert first.stop("the reason")["status"] == "idle" and path.exists()
        first.disconnect()

        bus = SimBus(plain.cal)
        restarted = Arm(bus, plain.cal, latch=StopLatch(path))
        assert "the reason" in refused(lambda: restarted.set_gripper(40)) and bus.writes == []
        StopLatch(path).clear()
        assert restarted.set_gripper(40, speed_dps=60).status in ("reached", "settled")

        pan = restarted.state().joints_deg["shoulder_pan"]
        moved = when_moved(bus, "shoulder_pan", 20)
        with ThreadPoolExecutor(1) as pool:  # a person stops it from another terminal
            motion = pool.submit(restarted.move_joints, {"shoulder_pan": pan + 40}, 10)
            assert moved.wait(5)
            assert StopLatch(path).set("from a terminal") is None
            assert motion.result(5).status == "stopped"
        assert "from a terminal" in restarted.state().halted
        restarted.stop("a later reason")
        assert "from a terminal" in restarted.state().halted, "the first reason is the one to look into"
        path.write_bytes(b"\xff not json")
        refused(lambda: restarted.set_gripper(40))
        StopLatch(path).clear()
        assert not restarted.halted
        restarted.disconnect()

        blocked = Path(folder) / "a file"
        blocked.write_text("")
        unsaved = Arm(SimBus(plain.cal), plain.cal, latch=StopLatch(blocked / "arm.stop.json"))
        assert "could not be saved" in unsaved.stop()["problem"]
        refused(lambda: unsaved.set_gripper(40))
        unsaved.disconnect()


def test_only_a_person_at_a_terminal_can_reset() -> None:
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, HOME=home, USERPROFILE=home)

        def script(action: str, typed: str = "") -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, str(ROOT / "stop_latch.py"), action], input=typed, env=env,
                                  capture_output=True, text=True, timeout=60)

        assert "not stopped" in script("status").stdout
        assert script("stop").returncode == 0
        assert script("reset", "reset\n").returncode == 1, "a piped answer cleared the stop"
        assert "a person stopped it" in script("status").stdout


def test_a_lost_usb_link_stops_the_arm_and_supervision_resumes_with_it() -> None:
    arm, bus = make()
    assert arm.set_gripper(50.0, speed_dps=60).status in ("reached", "settled")
    latched, latch = threading.Event(), arm.latch.set
    arm.latch.set = lambda why: (latch(why), latched.set())[0]
    bus.unplugged = True
    assert latched.wait(15), "nobody noticed that the motors stopped answering"
    assert "lost contact" in arm.latch.reason and arm.watchdog_error
    acted, check = threading.Event(), arm._check_thermal

    def watch(temps):
        action = check(temps)
        if action == "release_all":
            acted.set()
        return action

    arm._check_thermal = watch
    bus.reg["Present_Temperature"]["elbow_flex"] = 70  # it got hot while nobody could read it
    bus.unplugged = False
    assert acted.wait(15), "the temperatures are not watched again after the link came back"
    assert not any(bus.reg["Torque_Enable"].values())
    refused(lambda: arm.set_gripper(40))
    arm.disconnect()


def test_unplugging_an_arm_whose_torque_is_off_does_not_stop_it() -> None:
    arm, bus = make()
    assert not any(arm.state().torque.values())
    noticed, reopen = threading.Event(), arm._reopen
    arm._reopen = lambda: (noticed.set(), reopen())
    bus.unplugged = True
    assert noticed.wait(15), "the lost link went unnoticed"
    assert not arm.halted
    arm.disconnect()


def test_a_lead_that_carries_a_load_never_exceeds_the_leash() -> None:
    arm, bus, reply, *_ = stopped_mid_move("elbow_flex", -30, 20, sag=90.0)
    assert reply["status"] == "held", reply
    assert abs(bus.reg["Goal_Position"]["elbow_flex"] - bus.pos["elbow_flex"]) <= LEASH
    arm.disconnect()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
