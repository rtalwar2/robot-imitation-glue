"""ur_left's Schunk EGK 40: cold-start-safe construction and a blocking move that treats a stall as done.

Both are ported from the bottle branch (robot_imitation_glue/hardware/gripper_startup.py and
collect_data_bottle._move_gripper_to), which is not on this branch. Why they exist:
- airo-mono's SchunkGripperProcess constructor spawns the MODBUS child, sleeps 1 s and never checks it came up; on a
  cold start the child sometimes dies right there and the first real command fails as a bare `queue.Empty`.
- move()'s AwaitableAction sleeps 0.11 s and then checks velocity, so it can report done while the fingers are still
  at the old width. Here completion is arrival OR stall-after-moving (a grasp stalls on the plug: the force limit).
"""

import time
from queue import Empty

# otter's left-arm gripper: MODBUS slave id 11 on the CH340 RS485 adapter in hub port usb-0:7.2 (ttyUSB2). Found
# 2026-10-29 by scanning ids 1-30 on every adapter: only 7.2 answers (id 11); 7.3 (an FTDI adapter) and usb-0:2 do
# not. On the bottle rig it was usb-0:7:1.0, before the hub; that path no longer exists. After any replug, check
# `ls -l /dev/serial/by-path/` and the id (the Schunk default is 12).
GRIPPER_PORT_LEFT = "/dev/serial/by-path/pci-0000:00:14.0-usb-0:7.2:1.0-port0,11,115200,8E1"
# set explicitly on every connect, as airo-mono's schunk_process example does: after a cold start the module's set
# velocity can be 0, and a MOVE_POS is then accepted but the fingers do not move (2026-10-29: "open" stayed closed)
GRIPPER_SPEED = 0.04  # m/s
MIN_MOVE_M = 0.002  # a commanded move further than this that changes the width less than this did not happen


def make_gripper(port=GRIPPER_PORT_LEFT, attempts=5, delay=1.5):
    """Construct the SchunkGripperProcess, retrying until its child answers a real queue round-trip."""
    from airo_robots.grippers.hardware.schunk_process import SchunkGripperProcess

    for attempt in range(1, attempts + 1):
        gripper = SchunkGripperProcess(usb_interface=port)
        healthy = False
        if gripper._process.is_alive():
            try:
                _ = gripper.speed  # completes only while the child's main loop is serving
                healthy = True
            except (Empty, RuntimeError):
                healthy = False
        if healthy:
            gripper.speed = GRIPPER_SPEED
            gripper.max_grasp_force = gripper.gripper_specs.min_force
            return gripper
        gripper.shutdown()
        if attempt < attempts:
            print(f"[gripper] child died during MODBUS init on {port} (attempt {attempt}/{attempts}), retrying")
            time.sleep(delay)
    raise RuntimeError(
        f"gripper never answered the MODBUS handshake after {attempts} attempts on {port}: check it is powered, the "
        "port path (ls -l /dev/serial/by-path/), and that no other process holds the port"
    )


def move_gripper_to(gripper, width, force=None, tol_m=0.002, timeout_s=10.0):
    """Command `width` (m between the fingers) and block until arrival or a stall after moving. Returns the width.

    Raises if the fingers did not move at all although the target was more than MIN_MOVE_M away, so a gripper that
    silently ignores the command (e.g. velocity 0) is never mistaken for "opened" or "closed on the plug"."""
    try:
        start = gripper.get_current_width()
        gripper.move(width, force=force)
        deadline = time.monotonic() + timeout_s
        started = False
        while time.monotonic() < deadline:
            current = gripper.get_current_width()
            if abs(current - width) <= tol_m:
                return current
            if gripper.is_moving():
                started = True
            elif started and abs(current - start) > MIN_MOVE_M:
                return current  # moved, then stalled: holding something, or a hard stop
            time.sleep(0.02)
    except Empty as exc:
        raise RuntimeError("[gripper] the gripper child process stopped answering (result-queue timeout)") from exc
    raise RuntimeError(
        f"[gripper] did not reach {width * 1000:.1f} mm within {timeout_s} s "
        f"(at {gripper.get_current_width() * 1000:.1f} mm)"
    )
