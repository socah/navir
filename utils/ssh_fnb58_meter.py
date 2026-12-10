"""USB acquisition on an SSH host; integrate on controller receipt timestamps.

Remote and controller monotonic clocks are NEVER compared. Network buffering
adds uncertainty; the normal gap/stall checks still reject missing coverage.
The remote worker uses the same stdlib-only collector as local acquisition.
"""
import base64
from collections import deque
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time

from utils.fnb58_meter import FNB58Meter, decode_packet


REMOTE_WORKER = r'''
import queue
import sys
import tempfile

messages = queue.Queue(maxsize=256)
overflow = threading.Event()

def emit(value):
    try:
        messages.put_nowait(value)
    except queue.Full:
        overflow.set()

def output():
    while True:
        value = messages.get()
        try:
            if value is None:
                return
            print(json.dumps(value), flush=True)
        finally:
            messages.task_done()

writer = threading.Thread(target=output, daemon=True)
writer.start()

class ForwardMeter(FNB58Meter):
    def record(self, row):
        # Never block USB reading/polling on a congested SSH connection.
        emit({"type": "report", "row": row})

try:
    with tempfile.TemporaryDirectory(prefix="navir-fnb58-") as directory:
        with ForwardMeter(Path(directory) / "trace.jsonl", DEVICE,
                          poll_only=POLL_ONLY, debug_commands=DEBUG_COMMANDS) as meter:
            emit({"type": "ready", "device": meter.device})
            while True:
                readable, _, _ = select.select([sys.stdin], [], [], 0.2)
                if readable:
                    line = sys.stdin.readline()
                    if not line or line.strip() == "stop":
                        break
                    raise RuntimeError("Unexpected meter control command")
                meter.check()
                if overflow.is_set():
                    raise RuntimeError("SSH meter output backlog; measurements are incomplete")
    if overflow.is_set():
        raise RuntimeError("SSH meter output backlog; measurements are incomplete")
    emit({"type": "closed"})
except BaseException as error:
    emit({"type": "error", "message": str(error)})
    # Best-effort delivery of the failure; do not hang on a broken network.
    writer.join(0.1)
    raise
else:
    messages.put(None, timeout=1)
    writer.join(timeout=5)
'''


class SSHFNB58Meter(FNB58Meter):
    def __init__(self, trace_path, host, device=None, python="python3", connect_timeout=20,
                 *, poll_only=False, debug_commands=False):
        if not host or host.startswith("-") or any(char.isspace() for char in host):
            raise ValueError("Use one SSH host/alias for --meter-host")
        self._initialize(trace_path, poll_only, debug_commands)
        self.host = host
        self.python = python
        self.requested_device = device
        self.device = device or "auto"
        self.connect_timeout = connect_timeout
        self.process = None
        self.ready = threading.Event()
        self.remote_ready = False
        self.remote_closed = False
        self.stderr_lines = deque(maxlen=20)
        self.stderr_thread = None
        self.last_remote_data_time = None

    def _command(self):
        source = Path(__file__).with_name("fnb58_meter.py").read_text()
        encoded = base64.b64encode(source.encode()).decode()
        bootstrap = ("import base64\n"
                     f"exec(compile(base64.b64decode({encoded!r}), '<navir-fnb58>', 'exec'), "
                     "globals())\n" + f"DEVICE = {self.requested_device!r}\n"
                     + f"POLL_ONLY = {self.poll_only!r}\nDEBUG_COMMANDS = {self.debug_commands!r}\n" + REMOTE_WORKER)
        # Not __main__: do not invoke the collector's standalone argument parser.
        bootstrap = "__name__ = 'navir_remote_meter'\n" + bootstrap
        command = shlex.join([self.python, "-u", "-c", bootstrap])
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", "--", self.host, command]

    def __enter__(self):
        try:
            self.stream = self.trace_path.open("x")
            self.process = subprocess.Popen(self._command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE, text=True, bufsize=1)
            self.stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
            self.stderr_thread.start()
            self.thread = threading.Thread(target=self._read_reports, daemon=True)
            self.thread.start()
            if not self.ready.wait(self.connect_timeout):
                raise RuntimeError(f"Timed out starting FNB58 acquisition on {self.host}")
            self.check()
            if not self.remote_ready:
                raise RuntimeError(f"FNB58 acquisition on {self.host} did not become ready")
            self.wait_until(time.perf_counter())
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def _read_stderr(self):
        for line in self.process.stderr:
            self.stderr_lines.append(line.rstrip())

    def _read_reports(self):
        try:
            for line in self.process.stdout:
                message = json.loads(line)
                kind = message.get("type")
                if kind == "ready":
                    self.device = message["device"]
                    self.remote_ready = True
                    self.ready.set()
                elif kind == "error":
                    raise RuntimeError(message["message"])
                elif kind == "closed":
                    self.remote_closed = True
                elif kind == "report":
                    self._receive(message["row"])
                else:
                    raise RuntimeError(f"Unexpected SSH meter message: {kind}")
            if not self.stop_event.is_set():
                raise RuntimeError("SSH meter connection ended unexpectedly")
        except BaseException as error:
            self.error = error
        finally:
            self.ready.set()

    def _receive(self, row):
        row = dict(row)
        received = time.perf_counter()
        row["meter_host"] = self.host
        row["meter_host_monotonic_seconds"] = row.pop("monotonic_seconds", None)
        row["meter_host_unix_seconds"] = row.pop("unix_seconds", None)
        row["monotonic_seconds"] = received
        row["unix_seconds"] = time.time()
        samples = []
        if "samples" in row:
            samples = decode_packet(bytes.fromhex(row["raw_hex"]))
            row["samples"] = samples
            if samples:
                remote_time = row["meter_host_monotonic_seconds"]
                if self.last_remote_data_time is not None:
                    gap = remote_time - self.last_remote_data_time
                    if not 0 < gap <= 0.5:
                        raise RuntimeError(f"Invalid remote USB report gap: {gap:g} s")
                self.last_remote_data_time = remote_time
        self.record(row)
        if samples:
            with self.lock:
                self.packets.append((received, sum(sample["power_w"] for sample in samples) / len(samples)))

    def check(self):
        try:
            super().check()
        except RuntimeError as error:
            detail = "\n".join(self.stderr_lines)
            raise RuntimeError(f"SSH FNB58 on {self.host}: {error}" + (f"\n{detail}" if detail else "")) from error

    def reading(self, start, end):
        result = super().reading(start, end)
        result["integration"] = ("Trapezoidal packet-mean power vs controller SSH receipt time; "
                                 "interpolated endpoints. SSH buffering/latency adds uncertainty.")
        return result

    def __exit__(self, *args):
        self.stop_event.set()
        try:
            if self.process:
                try:
                    if self.process.stdin and not self.process.stdin.closed:
                        self.process.stdin.write("stop\n")
                        self.process.stdin.flush()
                        self.process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                if self.thread:
                    self.thread.join(timeout=2)
                if self.stderr_thread:
                    self.stderr_thread.join(timeout=2)
                if self.stream:
                    self.record({"event": "ssh_meter_session_end", "meter_host": self.host,
                                 "remote_closed": self.remote_closed, "returncode": self.process.returncode,
                                 "error": str(self.error) if self.error else None,
                                 "stderr": list(self.stderr_lines), "monotonic_seconds": time.perf_counter()})
        finally:
            if self.stream:
                self.stream.close()
            if self.process:
                for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                    if pipe and not pipe.closed:
                        try:
                            pipe.close()
                        except OSError:
                            # Closing a buffered stdin can flush into an SSH
                            # process that has already exited. Preserve the
                            # acquisition error and still close the other pipes.
                            pass
        if not args or args[0] is None:
            if self.process and (self.error or self.process.returncode or not self.remote_closed):
                raise RuntimeError(f"FNB58 on {self.host} did not shut down cleanly; see {self.trace_path}")
