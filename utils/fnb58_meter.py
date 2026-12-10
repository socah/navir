"""Linux hidraw FNB58 acquisition; no reset or charger negotiation commands.

Protocol references: baryluk/fnirsi-usb-power-data-logger and OpenFNB58.
USB reports contain four nominal 100 Hz samples but no device timestamps.
Integration therefore uses packet mean power and host receipt monotonic time.
"""
import bisect
import errno
import json
import os
from pathlib import Path
import select
import struct
import threading
import time
import warnings


# Minimum interval between response-paced polls (upstream issue #19).
# This is NOT a timer for sending commands while no reports arrive.
POLL_INTERVAL_SECONDS = 0.003


def crc8(data):
    value = 0x42
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = ((value << 1) ^ (0x39 if value & 0x80 else 0)) & 0xff
    return value


def command(kind):
    payload = bytes([kind]) + bytes(61)
    return b"\xaa" + payload + bytes([crc8(payload)])


def decode_packet(data):
    if len(data) != 64 or data[0] != 0xaa:
        raise ValueError("Malformed FNB58 report")
    if crc8(data[1:63]) != data[63]:
        raise ValueError("FNB58 report CRC mismatch")
    if data[1] != 4:
        return []
    samples = []
    for index in range(4):
        offset = 2 + 15 * index
        voltage, current, dp, dn = struct.unpack_from("<IIHH", data, offset)
        voltage, current = voltage / 100000, current / 100000
        samples.append({"voltage_v": voltage, "current_a": current,
                        "power_w": voltage * current, "dp_v": dp / 1000,
                        "dn_v": dn / 1000,
                        "temperature_c": struct.unpack_from("<H", data, offset + 13)[0] / 10})
    return samples


def device_paths():
    devices = []
    for node in Path("/sys/class/hidraw").glob("hidraw*"):
        # Walk ancestors: Linux layouts differ in where HID_ID is exposed.
        for parent in (node / "device").resolve().parents:
            event = parent / "uevent"
            if event.exists() and "product=2e3c/5558/" in event.read_text().lower():
                devices.append(str(Path("/dev") / node.name))
                break
    return devices


def find_device():
    devices = device_paths()
    if len(devices) == 1:
        return devices[0]
    # A wedged controller can leave an old node behind after reconnection.
    # HIDIOCGRAWINFO still succeeds on such nodes, so test a harmless stream-
    # enable write instead. Never reset the meter or negotiate supply voltage.
    live = []
    for device in devices:
        fd = None
        try:
            fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
            # hidraw requires a zero report-ID byte for unnumbered reports.
            # Linux strips this byte; the meter receives the 64-byte command.
            report = b"\x00" + command(0x82)
            if os.write(fd, report) != len(report):
                raise RuntimeError(f"Short FNB58 discovery write to {device}")
            live.append(device)
        except PermissionError:
            # Do not mistake a live but inaccessible meter for a stale node.
            live.append(device)
        except OSError as error:
            if error.errno not in (errno.ENODEV, errno.ENOENT, errno.ENXIO):
                raise
        finally:
            if fd is not None:
                os.close(fd)
    devices = live
    if len(devices) != 1:
        raise RuntimeError(f"Expected one usable FNB58, found {len(devices)}; use --meter-device for an explicit device")
    return devices[0]


def integrate_packets(packets, start, end, max_gap=0.5):
    """Trapezoids with interpolated endpoints; reject missing/stale coverage."""
    if end <= start:
        raise ValueError("Meter interval must have positive duration")
    times = [packet[0] for packet in packets]
    left = bisect.bisect_right(times, start) - 1
    right = bisect.bisect_left(times, end)
    if left < 0 or right >= len(packets):
        raise RuntimeError("Meter trace does not bracket the entire interval")
    selected = packets[left:right + 1]
    joules = 0.0
    gaps = []
    for (t0, p0), (t1, p1) in zip(selected, selected[1:]):
        gap = t1 - t0
        if gap <= 0 or gap > max_gap:
            raise RuntimeError(f"Invalid meter trace gap: {gap:.6f} s (limit {max_gap:g} s)")
        gaps.append(gap)
        a, b = max(start, t0), min(end, t1)
        if b > a:
            pa = p0 + (p1 - p0) * (a - t0) / gap
            pb = p0 + (p1 - p0) * (b - t0) / gap
            joules += (pa + pb) * (b - a) / 2
    return {"measured_mwh": joules / 3.6, "integrated_joules": joules,
            "packets_used": len(selected), "max_packet_gap_seconds": max(gaps, default=0),
            "integration": "Trapezoidal packet-mean power vs host monotonic receipt time; interpolated interval endpoints"}


class FNB58Meter:
    def __init__(self, trace_path, device=None, *, poll_only=False, debug_commands=False):
        self.trace_path = Path(trace_path)
        # Diagnostic mode must not send discovery's stream-enable probes.
        if poll_only and device is None:
            devices = device_paths()
            if len(devices) != 1:
                raise RuntimeError("Poll-only mode requires one FNB58 node; use --device to select explicitly")
            device = devices[0]
        self.device = device or find_device()
        if self.device not in device_paths():
            raise ValueError(f"{self.device} is not an FNB58 hidraw device")
        self._initialize(trace_path, poll_only, debug_commands)

    def _initialize(self, trace_path, poll_only=False, debug_commands=False):
        self.trace_path = Path(trace_path)
        self.packets = []
        self.lock = threading.Lock()
        self.trace_lock = threading.Lock()
        self.last_report = None
        self.stop_event = threading.Event()
        self.error = None
        self.fd = None
        self.stream = None
        self.thread = None
        self.poll_only = poll_only
        self.debug_commands = debug_commands

    def __enter__(self):
        try:
            try:
                self.fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
            except PermissionError as error:
                raise PermissionError(f"Cannot open {self.device}; install scripts/pi/70-navir-fnb58.rules on the USB meter host and grant its SSH user plugdev access, or use desktop uaccess (see docs/PI_EXPERIMENT_WORKFLOW.md)") from error
            self.stream = self.trace_path.open("x")
            # aa81 can reboot some firmware. Only enable streaming and poll.
            if not self.poll_only:
                self.write(0x82)
                time.sleep(0.05)
                self.write(0x82)
            self.thread = threading.Thread(target=self.collect, daemon=True)
            self.thread.start()
            self.wait_until(time.perf_counter())
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def write(self, kind):
        report = command(kind)
        # The descriptor has no Report ID item. hidraw's write buffer still
        # needs ID 0; reads and logged protocol bytes do not include this ID.
        buffer = b"\x00" + report
        if self.debug_commands:
            self.log_command("command_write_start", report)
        if os.write(self.fd, buffer) != len(buffer):
            raise RuntimeError("Short FNB58 command write")
        if self.debug_commands:
            self.log_command("command_write_complete", report)

    def log_command(self, event, report):
        self.record({"event": event, "unix_seconds": time.time(),
                     "monotonic_seconds": time.perf_counter(), "raw_hex": report.hex()})

    def record(self, row):
        with self.trace_lock:
            self.stream.write(json.dumps(row) + "\n")
            self.stream.flush()
            if row.get("samples"):
                self.last_report = row

    def rotate_trace(self, trace_path):
        """Change the output file without stopping/reinitializing the device."""
        path = Path(trace_path)
        with self.trace_lock:
            stream = path.open("x")
            try:
                # Preserve the last pre-boundary measurement for interpolation.
                if self.last_report is not None:
                    stream.write(json.dumps(self.last_report) + "\n")
                    stream.flush()
                self.stream.flush()
                self.stream.close()
            except BaseException:
                stream.close()
                raise
            self.stream = stream
            self.trace_path = path

    def collect(self):
        try:
            next_poll = 0
            poll_pending = False
            while not self.stop_event.is_set():
                # Upstream reads a report BEFORE checking whether to poll.
                # Do not turn refresh=3 ms into unsolicited 333-Hz writes.
                now = time.perf_counter()
                if poll_pending and now >= next_poll:
                    self.write(0x83)
                    next_poll = time.perf_counter() + POLL_INTERVAL_SECONDS
                    poll_pending = False
                # A buffered/quick response can arrive within the guard. Keep
                # its request pending and wake at the deadline, even if no
                # further data arrives. Otherwise request/response can deadlock.
                timeout = min(0.1, max(0.0, next_poll - time.perf_counter())) if poll_pending else 0.1
                readable, _, _ = select.select([self.fd], [], [], timeout)
                if not readable:
                    continue
                data = os.read(self.fd, 64)
                received = time.perf_counter()
                if not data:
                    raise RuntimeError("FNB58 disconnected")
                try:
                    samples = decode_packet(data)
                except ValueError as error:
                    self.record({"monotonic_seconds": received,
                                 "raw_hex": data.hex(), "error": str(error)})
                    raise
                self.record({"unix_seconds": time.time(), "monotonic_seconds": received,
                             "raw_hex": data.hex(), "samples": samples})
                if samples:
                    with self.lock:
                        self.packets.append((received, sum(s["power_w"] for s in samples) / len(samples)))
                poll_pending = True
        except BaseException as error:
            self.error = error

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"FNB58 acquisition failed: {self.error}") from self.error
        with self.lock:
            if self.packets and time.perf_counter() - self.packets[-1][0] > 5:
                raise RuntimeError("FNB58 stream stalled for more than five seconds")

    def wait_until(self, timestamp, timeout=5):
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            self.check()
            with self.lock:
                if self.packets and self.packets[-1][0] >= timestamp:
                    return
            time.sleep(0.01)
        raise RuntimeError("No fresh FNB58 measurements within five seconds; check USB/PC mode")

    def reading(self, start, end):
        self.wait_until(end["monotonic_seconds"])
        with self.lock:
            return integrate_packets(self.packets, start["monotonic_seconds"], end["monotonic_seconds"])

    def drain(self, quiet_seconds=1.0, max_seconds=5.0):
        """Read outstanding reports without polling; never extend energy coverage.

        Upstream issue #7 reports improved restart reliability when draining on
        exit. Bound total time as firmware may continue streaming indefinitely.
        """
        deadline = time.perf_counter() + max_seconds
        reports = 0
        reason = "time_limit"
        try:
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                readable, _, _ = select.select([self.fd], [], [], min(quiet_seconds, remaining))
                if not readable:
                    reason = "quiet" if remaining >= quiet_seconds else "time_limit"
                    break
                data = os.read(self.fd, 64)
                if not data:
                    reason = "disconnected"
                    break
                reports += 1
                self.record({"event": "shutdown_report", "unix_seconds": time.time(),
                             "monotonic_seconds": time.perf_counter(), "raw_hex": data.hex()})
        except OSError as error:
            reason = f"read_error: {error}"
        self.record({"event": "shutdown_drain_complete", "reports": reports,
                     "reason": reason, "monotonic_seconds": time.perf_counter()})
        if reason != "quiet":
            warnings.warn(f"FNB58 shutdown did not reach {quiet_seconds:g} s of silence ({reason}); "
                          "restart reliability is unverified. Do not automatically retry.", RuntimeWarning)

    def __exit__(self, *args):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        if self.fd is not None and self.stream and (not self.thread or not self.thread.is_alive()):
            self.drain()
        if self.stream:
            self.stream.close()
        if self.fd is not None:
            os.close(self.fd)


if __name__ == "__main__":
    import argparse
    import math

    parser = argparse.ArgumentParser(description="Check FNB58 USB acquisition without running a Pi benchmark")
    parser.add_argument("--device")
    parser.add_argument("--meter-host", default="local", help="USB meter SSH host/alias, or local (default)")
    parser.add_argument("--meter-python", default="python3", help="Python interpreter on the meter SSH host")
    parser.add_argument("--output", required=True, help="New raw JSONL trace path")
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--poll-only", action="store_true", help="Diagnostic: skip aa82 initialization (may not start streaming)")
    parser.add_argument("--debug-commands", action="store_true", help="Log each command before and after writing it to the raw trace")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    if args.meter_host == "local":
        meter_context = FNB58Meter(args.output, args.device, poll_only=args.poll_only,
                                  debug_commands=args.debug_commands)
    else:
        from utils.ssh_fnb58_meter import SSHFNB58Meter
        meter_context = SSHFNB58Meter(args.output, args.meter_host, args.device, python=args.meter_python,
                                     poll_only=args.poll_only, debug_commands=args.debug_commands)
    with meter_context as meter:
        start = {"monotonic_seconds": time.perf_counter()}
        deadline = start["monotonic_seconds"] + args.seconds
        while time.perf_counter() < deadline:
            time.sleep(min(0.1, max(0, deadline - time.perf_counter())))
            meter.check()
        end = {"monotonic_seconds": time.perf_counter()}
        reading = meter.reading(start, end)
        reading["mean_power_watts"] = reading["integrated_joules"] / (end["monotonic_seconds"] - start["monotonic_seconds"])
        print(json.dumps(reading, indent=2))
