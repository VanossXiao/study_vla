"""SO-101 pilot hardware adapter for the local LeRobot installation (Linux)."""

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import stat
import subprocess
import termios
import time


DEFAULT_FOLLOWER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00"
DEFAULT_LEADER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5114521-if00"
GRIPPER_ID = 6
REGISTERS = (0x38, 0x3A, 0x3C, 0x45)


def _check_idle(port, *, own_fd=False):
    """Detect other owners before opening and again under TIOCEXCL."""
    if not stat.S_ISCHR(os.stat(port).st_mode):
        raise ValueError(f"Expected a serial device: {port}")
    result = subprocess.run(["fuser", port], capture_output=True, text=True, timeout=5)
    if result.returncode not in (0, 1) or (result.returncode == 1 and result.stderr.strip()):
        raise OSError(f"Cannot check {port}: {result.stderr.strip()}")
    owners = set(result.stdout.split())
    if own_fd:
        owners.discard(str(os.getpid()))
    if owners:
        raise RuntimeError(f"Serial device busy: {port} (PID {', '.join(sorted(owners))})")


@contextmanager
def _exclusive_port(handler, port):
    """Own the same SDK file descriptor used for every transaction."""
    _check_idle(port)
    try:
        if not handler.openPort():
            raise ConnectionError(f"Cannot open {port}")
        fd = handler.ser.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        try:
            _check_idle(port, own_fd=True)
            yield
        finally:
            fcntl.ioctl(fd, termios.TIOCNXCL)
    finally:
        if handler.is_open:
            handler.closePort()


def _read_bytes(packet, port, address, length):
    data, comm, status = packet.readTxRx(port, GRIPPER_ID, address, length)
    if comm or status or len(data) != length:
        raise ConnectionError(
            f"Gripper ID {GRIPPER_ID} read 0x{address:02x}+{length} failed "
            f"(comm={comm}, servo_status=0x{status:02x}, received={len(data)})."
        )
    return bytes(data)


class _Pilot:
    def __init__(self, packet, port, follower_port, leader_port, follower=None, leader=None):
        self.packet = packet
        self.port = port
        self.follower = follower
        self.leader = leader
        firmware = _read_bytes(packet, port, 0x00, 2)
        model = _read_bytes(packet, port, 0x03, 2)
        self.metadata = {
            "gripper_id": GRIPPER_ID,
            "kit_servo": "Hiwonder HX-30HM (kit manual)",
            "reported_model_word_le": int.from_bytes(model, "little"),
            "model_bytes_hex": model.hex(),
            "firmware": f"{firmware[0]}.{firmware[1]}",
            "follower_port": str(follower_port),
            "leader_port": str(leader_port) if leader_port else None,
            "velocity_decoding": "Local LeRobot Present_Velocity uses bit 15 sign-magnitude; verify by opening/closing.",
            "load_current_decoding": "Unmodified unsigned little-endian words; HX-30HM firmware 2.43 documents load in permille and current in mA. Verify the installed firmware before quantitative use.",
            "register_reference": "https://github.com/Hiwonder/hiwonder-servo-sdk/blob/main/docs/register_table.md",
            "gripper_calibration": asdict(follower.calibration["gripper"]) if follower else None,
        }
        try:
            self._block_words()
            self.metadata["read_mode"] = "block"
        except ConnectionError as error:
            self._separate_words()  # fail here if an individual read is unhealthy
            self.metadata.update(read_mode="separate_registers", block_probe_error=str(error))

    def _block_words(self):
        block = _read_bytes(self.packet, self.port, REGISTERS[0], 15)
        return [int.from_bytes(block[i:i + 2], "little") for i in (0, 2, 4, 13)]

    def _separate_words(self):
        return [int.from_bytes(_read_bytes(self.packet, self.port, address, 2), "little")
                for address in REGISTERS]

    def sample(self):
        command = None
        if self.leader is not None:
            sent = self.follower.send_action(self.leader.get_action())
            command = sent["gripper.pos"]
        start = time.perf_counter()
        if self.metadata["read_mode"] == "block":
            pos, speed, load, current = self._block_words()
        else:
            pos, speed, load, current = self._separate_words()
        read_ms = (time.perf_counter() - start) * 1000
        return {
            "command_pct": command, "position_raw": pos, "velocity_raw": speed,
            "load_raw": load, "current_raw": current,
            "velocity": -(speed & 0x7fff) if speed & 0x8000 else speed,
            "load": load, "current": current, "read_ms": read_ms,
        }


@contextmanager
def open_pilot(follower_port, leader_port=None):
    """Probe uses only SDK READ instructions; teleop commands mirror the human leader."""
    import scservo_sdk as scs

    follower_port = str(Path(follower_port).resolve(strict=True))
    if leader_port is None:
        handler = scs.PortHandler(follower_port)
        with _exclusive_port(handler, follower_port):
            yield _Pilot(scs.PacketHandler(0), handler, follower_port, None)
        return

    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

    leader_port = str(Path(leader_port).resolve(strict=True))
    if os.path.samefile(follower_port, leader_port):
        raise ValueError("Leader and follower must use separate serial devices.")
    leader = SO101Leader(SO101LeaderConfig(id="leader1", port=leader_port))
    follower = SO101Follower(SO101FollowerConfig(id="follower1", port=follower_port))
    with ExitStack() as stack:
        for arm in (leader, follower):
            if not arm.calibration:
                raise RuntimeError(f"Missing calibration for {arm.id}: {arm.calibration_fpath}")
            stack.enter_context(_exclusive_port(arm.bus.port_handler, arm.bus.port))
            # The port is already open and exclusively owned. Run the same read-only
            # startup checks as MotorsBus.connect() without reopening its descriptor.
            arm.bus._handshake()
            arm.bus.set_timeout()
            if not arm.is_calibrated:
                raise RuntimeError(f"{arm.id} calibration mismatch. Check the existing calibration before teleoperation.")
        pilot = _Pilot(follower.bus.packet_handler, follower.bus.port_handler, follower_port,
                       leader_port, follower, leader)
        # Normal teleoperation configuration. No calibration or trajectories are issued.
        for arm in (leader, follower):
            stack.callback(arm.bus.disable_torque, num_retry=2)
            arm.configure()
        yield pilot
