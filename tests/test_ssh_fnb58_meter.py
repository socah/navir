import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tests.test_fnb58_meter import data_packet
from utils.ssh_fnb58_meter import SSHFNB58Meter


FAKE_WORKER = '''
import json, select, sys, time
def emit(value): print(json.dumps(value), flush=True)
emit({"type": "ready", "device": "/dev/hidraw99"})
while True:
    if select.select([sys.stdin], [], [], 0.02)[0]:
        if sys.stdin.readline().strip() == "stop": break
    emit({"type": "report", "row": {"monotonic_seconds": time.perf_counter()+1000000,
          "unix_seconds": time.time()+100, "raw_hex": PACKET, "samples": ["ignored"]}})
emit({"type": "report", "row": {"event": "shutdown_drain_complete", "reports": 0,
      "reason": "quiet", "monotonic_seconds": time.perf_counter()+1000000}})
emit({"type": "closed"})
'''.replace("PACKET", repr(data_packet().hex()))


class SSHMeterTests(unittest.TestCase):
    def test_production_remote_worker_with_simulated_usb_collector(self):
        source = '''
import json, select, threading, time
from pathlib import Path
class FNB58Meter:
    def __init__(self, path, device, **kwargs):
        self.device = device or "/dev/hidraw88"
        self.stop = threading.Event()
    def __enter__(self):
        def collect():
            while not self.stop.wait(0.02):
                self.record({"raw_hex": PACKET, "samples": [],
                             "monotonic_seconds": time.perf_counter()})
        self.thread = threading.Thread(target=collect)
        self.thread.start()
        return self
    def check(self): pass
    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.record({"event": "shutdown_drain_complete", "reason": "quiet",
                     "monotonic_seconds": time.perf_counter()})
'''.replace("PACKET", repr(data_packet().hex()))
        with tempfile.TemporaryDirectory() as directory:
            meter = SSHFNB58Meter(Path(directory) / "trace.jsonl", "rigel")
            with patch("utils.ssh_fnb58_meter.Path.read_text", return_value=source):
                bootstrap = shlex.split(meter._command()[-1])[-1]
            with patch.object(meter, "_command", return_value=[sys.executable, "-u", "-c", bootstrap]):
                with meter:
                    self.assertEqual(meter.device, "/dev/hidraw88")
                    self.assertGreater(len(meter.packets), 0)
            self.assertTrue(meter.remote_closed)
            self.assertEqual(meter.process.returncode, 0)

    def test_stream_rotation_integration_and_clean_stop_use_controller_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "preflight.jsonl"
            trial = Path(directory) / "trial.jsonl"
            meter = SSHFNB58Meter(trace, "rigel")
            with patch.object(meter, "_command", return_value=[sys.executable, "-u", "-c", FAKE_WORKER]):
                with meter:
                    self.assertEqual(meter.device, "/dev/hidraw99")
                    start = {"monotonic_seconds": time.perf_counter()}
                    meter.rotate_trace(trial)
                    time.sleep(0.06)
                    end = {"monotonic_seconds": time.perf_counter()}
                    reading = meter.reading(start, end)
                    self.assertAlmostEqual(reading["integrated_joules"],
                                           10 * (end["monotonic_seconds"] - start["monotonic_seconds"]))
                    self.assertIn("SSH receipt time", reading["integration"])
            self.assertFalse(meter.thread.is_alive())
            self.assertEqual(meter.process.returncode, 0)
            self.assertTrue(meter.remote_closed)
            rows = [json.loads(line) for line in trial.read_text().splitlines()]
            samples = [row for row in rows if row.get("samples")]
            self.assertGreater(len(samples), 1)
            self.assertTrue(all(row["meter_host"] == "rigel" for row in samples))
            self.assertTrue(all(row["meter_host_monotonic_seconds"] - row["monotonic_seconds"] > 999000
                                for row in samples))
            self.assertTrue(rows[-1]["remote_closed"])
            self.assertEqual(rows[-1]["event"], "ssh_meter_session_end")

    def test_remote_error_and_unexpected_eof_fail_instead_of_returning_readings(self):
        scripts = [
            'import json; print(json.dumps({"type":"error","message":"permission denied on rigel"}),flush=True); raise SystemExit(1)',
            'import json; print(json.dumps({"type":"ready","device":"/dev/hidraw99"}),flush=True)',
        ]
        for script in scripts:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                meter = SSHFNB58Meter(Path(directory) / "trace.jsonl", "rigel", connect_timeout=1)
                with patch.object(meter, "_command", return_value=[sys.executable, "-u", "-c", script]):
                    with self.assertRaises(RuntimeError):
                        with meter:
                            meter.wait_until(time.perf_counter(), timeout=0.2)
                self.assertIsNotNone(meter.process.poll())
                self.assertTrue(meter.stream.closed)

    def test_receive_revalidates_crc_and_rejects_remote_usb_gaps(self):
        meter = SSHFNB58Meter("unused.jsonl", "rigel")
        meter.stream = io.StringIO()
        row = {"monotonic_seconds": 1000000, "raw_hex": data_packet().hex(), "samples": []}
        meter._receive(row)
        self.assertEqual(len(meter.packets), 1)
        with self.assertRaisesRegex(RuntimeError, "remote USB report gap"):
            meter._receive(dict(row, monotonic_seconds=1000001))
        bad = bytearray(data_packet())
        bad[5] ^= 1
        with self.assertRaisesRegex(ValueError, "CRC"):
            meter._receive(dict(row, raw_hex=bad.hex()))

    def test_existing_trace_is_not_overwritten_or_connected(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            trace.write_text("retained")
            with patch("utils.ssh_fnb58_meter.subprocess.Popen") as popen:
                with self.assertRaises(FileExistsError):
                    with SSHFNB58Meter(trace, "rigel"):
                        pass
                popen.assert_not_called()
            self.assertEqual(trace.read_text(), "retained")

    def test_remote_command_is_quoted_stdlib_worker_not_repository_install(self):
        meter = SSHFNB58Meter("unused.jsonl", "leo@rigel", "/dev/hidraw2", python="/path with spaces/python3")
        command = meter._command()
        self.assertEqual(command[-2], "leo@rigel")
        python, unbuffered, flag, source = shlex.split(command[-1])
        self.assertEqual(python, "/path with spaces/python3")
        self.assertEqual((unbuffered, flag), ("-u", "-c"))
        compile(source, "remote-worker", "exec")
        self.assertIn("DEVICE = '/dev/hidraw2'", source)
        self.assertIn("ServerAliveInterval=5", command)
        for host in ("", "-oProxyCommand=bad", "rigel other"):
            with self.assertRaises(ValueError):
                SSHFNB58Meter("unused.jsonl", host)


if __name__ == "__main__":
    unittest.main()
