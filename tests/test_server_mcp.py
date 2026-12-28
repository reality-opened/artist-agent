"""End to end through the MCP protocol, as an agent sees it: spawn `server.py --sim` over stdio and drive it.
Run from the repo root (~2-3 min): .venv\\Scripts\\python.exe -m tests.test_server_mcp
"""

import asyncio
import base64
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent
TOOLS = {"arm_status", "move_joints", "move_to", "move_by", "set_gripper", "grasp", "stop", "release_torque", "park",
         "look", "find_objects", "locate_point", "find_marker", "servo_to", "calibrate_camera", "calibrate_rig",
         "auto_calibration", "grasp_planner_status", "propose_grasps", "propose_part_grasps", "check_pose", "execute_grasp"}
READ_ONLY = {"arm_status", "look", "find_objects", "locate_point", "grasp_planner_status", "propose_grasps",
             "propose_part_grasps", "check_pose"}
REAL_RIG = ROOT / "calibration" / "rig.json"


def text(result) -> str:
    return " ".join(getattr(c, "text", "") for c in result.content)


def data(result) -> dict:
    assert not result.is_error, text(result)
    out = result.structured_content
    return out.get("result", out) if isinstance(out, dict) and set(out) == {"result"} else out


def digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


async def scenario() -> None:
    rig_before = digest(REAL_RIG)
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py"), "--sim"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name: t for t in (await session.list_tools()).tools}
            assert TOOLS <= set(tools), set(tools)
            assert all(tools[n].description for n in TOOLS)
            assert tools["move_to"].output_schema and "status" in str(tools["move_to"].output_schema)

            st = data(await session.call_tool("arm_status", {}))
            assert st["calibration_ok"] and st["busy"] is False and "simulation" in st["rig_calibration"], st
            assert st["halted"] is None and not any(st["torque"].values()), "the first status call must not touch the arm"
            read_only = {n for n, t in tools.items() if t.annotations.read_only_hint}
            assert read_only == READ_ONLY, read_only
            assert st["tcp_above_bench_mm"] > 100, st["tcp_above_bench_mm"]

            refused = await session.call_tool("release_torque", {"which": "all"})
            assert refused.is_error and "confirm" in text(refused), text(refused)
            refused = await session.call_tool("move_joints", {"targets": {"shoulder_lift": -20}})
            assert refused.is_error and "outside" in text(refused), text(refused)
            refused = await session.call_tool("move_by", {"dx_mm": 0, "dy_mm": 0, "dz_mm": -200})
            assert refused.is_error and "bench" in text(refused), text(refused)

            found = data(await session.call_tool("find_objects", {}))
            assert found["arm_excluded"] and found["frame_note"] is None, found
            cans = [o for o in found["objects"] if o["kind"] == "round_top" and abs(o["radius_mm"] - 33) < 4]
            assert len(cans) == 1, found["objects"]
            can = cans[0]
            assert abs(can["top_center_base_mm"][0] - 300) < 4 and abs(can["top_center_base_mm"][1] - 60) < 4, can
            assert abs(can["top_center_base_mm"][2] - 122) < 4 and abs(can["approach_base_mm"][2] - 182) < 4, can
            print(f"  find_objects: {len(found['objects'])} object(s), can top at {can['top_center_base_mm']} mm (base)")

            shot = await session.call_tool("look", {"grid": True})
            img = shot.content[0]
            assert img.type == "image" and img.mime_type == "image/jpeg"
            assert base64.b64decode(img.data)[:2] == b"\xff\xd8"

            u, v = can["image_px"]
            point = data(await session.call_tool("locate_point", {"u_px": u, "v_px": v}))
            assert point["source"] == "depth" and point["point_base_mm"] is not None, point
            assert abs(point["point_base_mm"][0] - 300) < 40 and abs(point["point_base_mm"][1] - 60) < 40, point

            x, y, z = can["approach_base_mm"]
            moved = data(await session.call_tool("move_to", {"x_mm": x, "y_mm": y, "z_mm": z}))
            print(f"  move_to approach: {moved['status']}, TCP {moved['tcp_error_mm']} mm from it")
            assert moved["status"] in ("reached", "off_target") and moved["tcp_error_mm"] < 15, moved

            marker = data(await session.call_tool("find_marker", {}))
            assert marker["confirmed_by_motion"] and marker["marker_base_mm"] is not None, marker
            xc, yc, zc = can["approach_cam_mm"]
            servo = data(await session.call_tool("servo_to", {"x_cam_mm": xc, "y_cam_mm": yc, "z_cam_mm": zc}))
            print(f"  servo_to: {servo['status']}, {servo['error_mm']} mm after {servo['probes']} probes + "
                  f"{servo['iterations']} steps ({servo['duration_s']} s)")
            assert servo["status"] in ("reached", "resolution_floor") and servo["error_mm"] <= 8, servo

            for name in ("calibrate_camera", "calibrate_rig"):
                refused = await session.call_tool(name, {})
                assert refused.is_error and "confirm=true" in text(refused), text(refused)
            data(await session.call_tool("set_gripper", {"opening_pct": 90}))
            cal = data(await session.call_tool("calibrate_camera", {"confirm": True}))
            print(f"  calibrate_camera: {cal['poses']} poses, rms {cal['rms_mm']} mm -> {cal['saved']}")
            grip = data(await session.call_tool("arm_status", {}))["gripper_opening_pct"]
            assert abs(grip - 20) < 5, f"calibrate_camera left the gripper at {grip} %"
            # bench height pinned: the 10 mm ball's front-surface bias along the bench normal stays in the residual
            assert cal["status"] == "calibrated" and cal["rms_mm"] < 5.0 and "artist-agent-sim-rig" in cal["saved"], cal
            again = data(await session.call_tool("find_objects", {}))
            can2 = [o for o in again["objects"] if o["kind"] == "round_top"][0]
            shift = max(abs(a - b) for a, b in zip(can2["top_center_base_mm"], can["top_center_base_mm"]))
            print(f"  after recalibration the can moved {shift:.1f} mm in the base frame")
            # the marker is measured on its front surface: that constant camera-frame bias ends up in the camera pose
            assert shift < 10, (shift, can2)

            grasp = data(await session.call_tool("grasp", {}))
            assert grasp["held"] is False and "nothing" in grasp["reason"], grasp
            park = data(await session.call_tool("park", {}))
            assert park["status"] in ("reached", "settled"), park

            pan = data(await session.call_tool("arm_status", {}))["joints_deg"]["shoulder_pan"]
            slow = asyncio.create_task(session.call_tool("move_joints", {"targets": {"shoulder_pan": pan - 40},
                                                                         "speed_deg_s": 8}))
            await asyncio.sleep(1.5)
            busy = await session.call_tool("move_by", {"dx_mm": 0, "dy_mm": 0, "dz_mm": 5})
            assert busy.is_error and "another motion" in text(busy), text(busy)
            stopped = data(await session.call_tool("stop", {}))
            moved = data(await slow)
            assert stopped["status"] == "held" and moved["status"] == "stopped", (stopped, moved)
            print(f"  stop mid-move: pan stopped after {moved['final']['shoulder_pan'] - pan:+.1f} deg of -40")

            state = data(await session.call_tool("arm_status", {}))
            assert "stop was called" in state["halted"] and any(state["torque"].values())
            assert data(await session.call_tool("stop", {}))["status"] == "idle"
            assert not (await session.call_tool("look", {})).is_error
            for name, args in (("move_by", {"dx_mm": 0, "dy_mm": 0, "dz_mm": 5}),
                               ("set_gripper", {"opening_pct": 90}), ("find_marker", {}), ("park", {}),
                               ("calibrate_camera", {"confirm": True})):
                refused = await session.call_tool(name, args)
                assert refused.is_error and "a person" in text(refused), (name, text(refused))
            released = data(await session.call_tool("release_torque", {"which": "all", "confirm": True}))
            assert released["status"] == "released"
            state = data(await session.call_tool("arm_status", {}))
            assert state["halted"] and not any(state["torque"].values())
    assert digest(REAL_RIG) == rig_before, "a simulation run modified the real calibration/rig.json"


def test_mcp_session_in_sim() -> None:
    asyncio.run(scenario())


def test_reading_tools_never_touch_an_arm_left_away_from_rest() -> None:
    import argparse

    import server
    from sim import FIELD_REST_TICKS

    device = server.Rig(argparse.Namespace(sim=True, gemini_serial="SIM", robot_id="exp23_follower"))
    bus = device.arm.bus
    for motor, tick in {"shoulder_pan": FIELD_REST_TICKS["shoulder_pan"] + 200, "gripper": 1100}.items():
        bus.pos[motor], bus.reg["Goal_Position"][motor] = float(tick), tick
    real, server.Rig = server.Rig, lambda args: device
    try:
        mcp = server.build(device.args)
    finally:
        server.Rig = real
    left = dict(bus.pos)
    for name, args in (("arm_status", {}), ("look", {}), ("find_objects", {}), ("locate_point", {"u_px": 500, "v_px": 300})):
        assert not asyncio.run(mcp.call_tool(name, args)).is_error, name
    assert bus.writes == [] and bus.pos == left, bus.writes[:3]
    device.auto.close()
    device.arm.disconnect()


def test_a_client_that_goes_away_mid_motion_stops_the_arm() -> None:
    process = subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--sim"], cwd=str(ROOT), stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE)
    sent = 0

    def post(method: str, params: dict) -> int:
        nonlocal sent
        sent += 1
        process.stdin.write((json.dumps(dict(jsonrpc="2.0", id=sent, method=method, params=params)) + "\n").encode())
        process.stdin.flush()
        return sent

    def ask(method: str, params: dict) -> dict:
        wanted = post(method, params)
        for line in process.stdout:
            message = json.loads(line)
            if message.get("id") == wanted:
                return message["result"]
        raise AssertionError(f"the server ended before it answered {method}")

    def status() -> dict:
        return ask("tools/call", dict(name="arm_status", arguments={}))["structuredContent"]

    try:
        ask("initialize", dict(protocolVersion="2025-06-18", capabilities={}, clientInfo=dict(name="test", version="0")))
        process.stdin.write(b'{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
        pan = status()["joints_deg"]["shoulder_pan"]
        post("tools/call", dict(name="move_joints", arguments=dict(targets=dict(shoulder_pan=pan - 80), speed_deg_s=5)))
        while abs(status()["joints_deg"]["shoulder_pan"] - pan) < 2:
            pass
        left = time.monotonic()
        process.stdin.close()
        process.wait(30)
        took = time.monotonic() - left
        print(f"  the server ended {took:.1f} s after its client went away, 16 s into which the arm was asked to move")
        assert took < 5, f"the arm kept moving for {took:.1f} s with nobody there"
    finally:
        process.kill()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
