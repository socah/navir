import io
import argparse
import errno
import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.pi.pi_experiments import run_manual_remote, test_model as run_model_test
from utils.fnb58_meter import command, crc8, decode_packet, find_device, FNB58Meter, integrate_packets


def data_packet():
    data = bytearray(64)
    data[:2] = b"\xaa\x04"
    for i in range(4):
        struct.pack_into("<IIHHBH", data, 2 + 15 * i, 500000, 200000, 600, 0, 1, 250)
    data[63] = crc8(data[1:63])
    return bytes(data)


REMOTE = '''
import json, sys
def event(name, **kw): print(json.dumps(dict(event=name, **kw)), flush=True)
event("warmup_complete")
assert sys.stdin.readline().strip() == "idle-start"
event("idle_measurement_start", unix_seconds=1.0)
assert sys.stdin.readline().strip() == "idle-stop"
event("idle_measurement_end", unix_seconds=2.0)
assert sys.stdin.readline().strip() == "run"
event("settling_start")
assert sys.stdin.readline().strip() == "start"
event("measurement_start", unix_seconds=3.0)
assert sys.stdin.readline().strip() == "stop"
event("measurement_end", unix_seconds=4.0, completed_invocations=11, completed_invocations_by_stop_request=10)
'''


class FakeMeter:
    trace_path = Path("test.meter.jsonl")
    device = "/dev/hidraw6"

    def __init__(self):
        self.readings = 0

    def check(self):
        pass

    def reading(self, start, end):
        self.readings += 1
        power = 2 if self.readings == 1 else 5
        duration = end["monotonic_seconds"] - start["monotonic_seconds"]
        return {"measured_mwh": power * duration / 3.6, "integrated_joules": power * duration}


class FNB58Tests(unittest.TestCase):
    def test_commands_match_protocol_without_reset_or_voltage_trigger(self):
        self.assertEqual(command(0x82), b"\xaa\x82" + bytes(61) + b"\x96")
        self.assertEqual(command(0x83), b"\xaa\x83" + bytes(61) + b"\x9e")

    def test_decode_all_four_samples_and_crc(self):
        packet = data_packet()
        samples = decode_packet(packet)
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0]["voltage_v"], 5)
        self.assertEqual(samples[0]["current_a"], 2)
        self.assertEqual(samples[0]["power_w"], 10)
        self.assertEqual(samples[0]["temperature_c"], 25)
        bad = bytearray(packet)
        bad[10] ^= 1
        for data in (bytes(bad), packet[:20], bytes(64)):
            with self.assertRaises(ValueError):
                decode_packet(data)
        self.assertEqual(decode_packet(command(0x82)), [])

    def test_integrates_actual_receipt_time_with_interpolated_boundaries(self):
        packets = [(0, 2), (0.2, 4), (0.4, 6)]
        reading = integrate_packets(packets, 0.1, 0.3)
        self.assertAlmostEqual(reading["integrated_joules"], 0.8)
        self.assertAlmostEqual(reading["measured_mwh"], 0.8 / 3.6)
        self.assertEqual(reading["packets_used"], 3)

    def test_missing_coverage_and_gaps_are_not_filled_silently(self):
        for packets, start, end in (([(0, 2), (1, 2)], 0.1, 0.9),
                                    ([(0, 2), (0.2, 2)], -0.1, 0.1),
                                    ([(0, 2), (0.2, 2)], 0.1, 0.3)):
            with self.assertRaises(RuntimeError):
                integrate_packets(packets, start, end)
        with self.assertRaises(ValueError):
            integrate_packets([], 1, 1)

    def test_discovery_requires_unambiguous_fnb58_and_explicit_device_is_validated(self):
        for devices in ([], ["/dev/hidraw1", "/dev/hidraw2"]):
            with patch("utils.fnb58_meter.device_paths", return_value=devices), \
                 patch("utils.fnb58_meter.os.open", side_effect=[10, 11]), \
                 patch("utils.fnb58_meter.os.write", return_value=65), \
                 patch("utils.fnb58_meter.os.close"):
                with self.assertRaises(RuntimeError):
                    find_device()
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            self.assertEqual(find_device(), "/dev/hidraw6")
            with self.assertRaises(ValueError):
                FNB58Meter("trace.jsonl", "/dev/hidraw0")

    def test_discovery_ignores_stale_nodes_and_rechecks_on_each_call(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6", "/dev/hidraw3"]), \
             patch("utils.fnb58_meter.os.open", side_effect=[10, 11, 12, 13]), \
             patch("utils.fnb58_meter.os.write", side_effect=[OSError(errno.ENODEV, "No such device"), 65,
                                                             65, OSError(errno.ENODEV, "No such device")]) as write, \
             patch("utils.fnb58_meter.os.close") as close:
            self.assertEqual(find_device(), "/dev/hidraw3")
            self.assertEqual(find_device(), "/dev/hidraw6")
            self.assertEqual(close.call_count, 4)
            self.assertTrue(all(call.args[1] == b"\x00" + command(0x82) for call in write.call_args_list))

    def test_discovery_does_not_hide_permission_or_other_io_failures(self):
        devices = ["/dev/hidraw6", "/dev/hidraw3"]
        with patch("utils.fnb58_meter.device_paths", return_value=devices), \
             patch("utils.fnb58_meter.os.open", side_effect=[PermissionError(), 11]), \
             patch("utils.fnb58_meter.os.write", return_value=65), \
             patch("utils.fnb58_meter.os.close"):
            with self.assertRaisesRegex(RuntimeError, "found 2"):
                find_device()
        with patch("utils.fnb58_meter.device_paths", return_value=devices), \
             patch("utils.fnb58_meter.os.open", return_value=10), \
             patch("utils.fnb58_meter.os.write", side_effect=OSError(errno.EIO, "I/O error")), \
             patch("utils.fnb58_meter.os.close"):
            with self.assertRaises(OSError):
                find_device()

    def test_stream_retains_raw_samples_integrates_and_closes_device(self):
        host, device = socket.socketpair(type=socket.SOCK_DGRAM)
        fd = host.detach()
        stop = threading.Event()
        def stream():
            while not stop.wait(0.02):
                device.send(data_packet())
        thread = threading.Thread(target=stream, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory:
                trace = Path(directory) / "trace.jsonl"
                with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]), \
                     patch("utils.fnb58_meter.os.open", return_value=fd):
                    with FNB58Meter(trace) as meter:
                        start = {"monotonic_seconds": time.perf_counter()}
                        time.sleep(0.03)
                        previous_trace = trace
                        trace = Path(directory) / "trial.jsonl"
                        meter.rotate_trace(trace)
                        self.assertTrue(meter.thread.is_alive())
                        self.assertEqual(meter.trace_path, trace)
                        time.sleep(0.06)
                        end = {"monotonic_seconds": time.perf_counter()}
                        reading = meter.reading(start, end)
                        stop.set()
                        thread.join(timeout=1)
                duration = end["monotonic_seconds"] - start["monotonic_seconds"]
                self.assertAlmostEqual(reading["integrated_joules"], 10 * duration)
                rows = [json.loads(line) for line in trace.read_text().splitlines()]
                self.assertEqual(rows[0]["raw_hex"], data_packet().hex())
                self.assertEqual(len(rows[0]["samples"]), 4)
                self.assertTrue(previous_trace.stat().st_size)
                self.assertFalse(meter.thread.is_alive())
                with self.assertRaises(OSError):
                    os.fstat(fd)
        finally:
            stop.set()
            thread.join(timeout=1)
            device.close()

    def test_trace_rotation_never_overwrites_or_writes_device(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]), \
             patch("utils.fnb58_meter.os.write") as write:
            path = Path(directory) / "original.jsonl"
            meter = FNB58Meter(path, "/dev/hidraw6")
            meter.stream = path.open("x")
            row = {"monotonic_seconds": 1, "raw_hex": data_packet().hex(),
                   "samples": decode_packet(data_packet())}
            meter.record(row)
            trial = Path(directory) / "trial.jsonl"
            try:
                meter.rotate_trace(trial)
                self.assertEqual(json.loads(trial.read_text()), row)
                with self.assertRaises(FileExistsError):
                    meter.rotate_trace(path)
                meter.record({"event": "still_open"})
                self.assertEqual(json.loads(trial.read_text().splitlines()[-1])["event"], "still_open")
                self.assertEqual(json.loads(path.read_text()), row)
                write.assert_not_called()
            finally:
                meter.stream.close()

    def test_model_job_keeps_preflight_meter_open_for_all_work(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(manual_meter=False, fnb58_meter=True,
                                      artifacts=directory, meter_device="/dev/hidraw6")
            with patch("scripts.pi.pi_experiments.FNB58Meter") as factory, \
                 patch("scripts.pi.pi_experiments._test_model") as execute:
                context = factory.return_value
                meter = context.__enter__.return_value

                def run(received_args, received_meter):
                    self.assertIs(received_args, args)
                    self.assertIs(received_meter, meter)
                    context.__exit__.assert_not_called()
                    return "completed"

                execute.side_effect = run
                self.assertEqual(run_model_test(args), "completed")
                factory.assert_called_once()
                context.__exit__.assert_called_once()

    def test_polls_follow_reports_with_three_ms_minimum_not_a_free_running_timer(self):
        for report_interval in (None, 0.001, 0.04):
            with self.subTest(report_interval=report_interval), \
                 patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
                meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
                meter.fd = 10
                meter.stream = io.StringIO()
                clock = [0.0]
                polls = []
                waits = []

                def write(fd, report):
                    self.assertEqual(report, b"\x00" + command(0x83))
                    self.assertTrue(meter.packets, "Must receive data before polling")
                    self.assertEqual(meter.packets[-1][0], clock[0])
                    polls.append(clock[0])
                    return len(report)

                def select_reports(read, write, error, timeout):
                    waits.append(timeout)
                    clock[0] += report_interval if report_interval is not None else timeout
                    if clock[0] >= 0.2:
                        meter.stop_event.set()
                    return (read if report_interval is not None else [], [], [])

                with patch("utils.fnb58_meter.time.perf_counter", side_effect=lambda: clock[0]), \
                     patch("utils.fnb58_meter.os.write", side_effect=write), \
                     patch("utils.fnb58_meter.select.select", side_effect=select_reports), \
                     patch("utils.fnb58_meter.os.read", return_value=data_packet()):
                    meter.collect()
                self.assertIsNone(meter.error)
                self.assertTrue(all(0 <= wait <= 0.1 for wait in waits))
                for previous, current in zip(polls, polls[1:]):
                    self.assertGreaterEqual(current - previous, 0.003 - 1e-9)
                    if report_interval == 0.04:
                        self.assertAlmostEqual(current - previous, 0.04)
                if report_interval is None:
                    self.assertEqual(polls, [])
                    self.assertEqual(meter.packets, [])
                else:
                    self.assertGreater(len(polls), 2)
                    self.assertLessEqual(len(polls), len(meter.packets))

    def test_quick_response_defers_one_poll_without_stopping_or_polling_forever(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
        meter.fd = 10
        meter.stream = io.StringIO()
        clock = [0.0]
        # First response, then a second only 1 ms after the first poll.
        arrivals = [0.04, 0.041]
        polls = []

        def select_reports(read, write, error, timeout):
            end = clock[0] + timeout
            if arrivals and arrivals[0] <= end:
                clock[0] = arrivals.pop(0)
                return (read, [], [])
            clock[0] = end
            if clock[0] > 0.2:
                meter.stop_event.set()
            return ([], [], [])

        def write(fd, report):
            polls.append(clock[0])
            return len(report)

        with patch("utils.fnb58_meter.time.perf_counter", side_effect=lambda: clock[0]), \
             patch("utils.fnb58_meter.os.write", side_effect=write), \
             patch("utils.fnb58_meter.select.select", side_effect=select_reports), \
             patch("utils.fnb58_meter.os.read", return_value=data_packet()):
            meter.collect()
        self.assertIsNone(meter.error)
        self.assertEqual(len(polls), 2)
        self.assertAlmostEqual(polls[0], 0.04)
        self.assertAlmostEqual(polls[1], 0.043)

    def test_shutdown_drains_without_commands_or_integrating_tail(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
        meter.fd = 10
        meter.stream = io.StringIO()
        meter.packets = [(1.0, 10)]
        with patch("utils.fnb58_meter.select.select", side_effect=[([10], [], []), ([], [], [])]), \
             patch("utils.fnb58_meter.os.read", return_value=data_packet()), \
             patch("utils.fnb58_meter.os.write") as write:
            meter.drain()
        write.assert_not_called()
        self.assertEqual(meter.packets, [(1.0, 10)])
        rows = [json.loads(line) for line in meter.stream.getvalue().splitlines()]
        self.assertEqual(rows[0]["event"], "shutdown_report")
        self.assertEqual(rows[0]["raw_hex"], data_packet().hex())
        self.assertEqual(rows[-1]["reports"], 1)
        self.assertEqual(rows[-1]["reason"], "quiet")

    def test_shutdown_drain_is_bounded_and_tolerates_disconnect(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
        meter.fd = 10
        meter.stream = io.StringIO()
        with patch("utils.fnb58_meter.time.perf_counter", side_effect=[0, 6, 6]), \
             patch("utils.fnb58_meter.select.select") as select_reports:
            with self.assertWarnsRegex(RuntimeWarning, "shutdown did not reach"):
                meter.drain()
        select_reports.assert_not_called()
        self.assertEqual(json.loads(meter.stream.getvalue())["reason"], "time_limit")
        meter.stream = io.StringIO()
        with patch("utils.fnb58_meter.select.select", side_effect=OSError(errno.ENODEV, "Gone")):
            with self.assertWarnsRegex(RuntimeWarning, "Do not automatically retry"):
                meter.drain()
        self.assertIn("read_error", json.loads(meter.stream.getvalue())["reason"])

    def test_shutdown_allows_one_second_of_silence_after_a_late_tail(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
        meter.fd = 10
        meter.stream = io.StringIO()
        clock = [0.0]
        arrivals = [0.04 * index for index in range(1, 37)]

        def select_reports(read, write, error, timeout):
            if arrivals and arrivals[0] <= clock[0] + timeout:
                clock[0] = arrivals.pop(0)
                return (read, [], [])
            clock[0] += timeout
            return ([], [], [])

        with patch("utils.fnb58_meter.time.perf_counter", side_effect=lambda: clock[0]), \
             patch("utils.fnb58_meter.select.select", side_effect=select_reports), \
             patch("utils.fnb58_meter.os.read", return_value=data_packet()):
            meter.drain()
        result = json.loads(meter.stream.getvalue().splitlines()[-1])
        self.assertEqual(result["reports"], 36)
        self.assertEqual(result["reason"], "quiet")
        self.assertAlmostEqual(clock[0], 2.44)

    def test_poll_only_skips_stream_enable_including_discovery_probes(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]), \
             patch("utils.fnb58_meter.find_device") as discover, \
             patch("utils.fnb58_meter.os.open", return_value=10), \
             patch("utils.fnb58_meter.os.close"), \
             patch("utils.fnb58_meter.os.write") as write, \
             patch("utils.fnb58_meter.threading.Thread"), \
             patch.object(FNB58Meter, "wait_until"):
            with FNB58Meter(Path(directory) / "trace.jsonl", poll_only=True):
                pass
            discover.assert_not_called()
            write.assert_not_called()
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6", "/dev/hidraw3"]), \
             patch("utils.fnb58_meter.find_device") as discover:
            with self.assertRaisesRegex(RuntimeError, "Poll-only mode"):
                FNB58Meter("unused.jsonl", poll_only=True)
            discover.assert_not_called()

    def test_command_debug_trace_records_before_and_after_write(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6", debug_commands=True)
        meter.fd = 10
        meter.stream = io.StringIO()

        def write(fd, report):
            self.assertEqual(report, b"\x00" + command(0x82))
            rows = [json.loads(line) for line in meter.stream.getvalue().splitlines()]
            self.assertEqual(rows[-1]["event"], "command_write_start")
            return len(report)

        with patch("utils.fnb58_meter.os.write", side_effect=write):
            meter.write(0x82)
        rows = [json.loads(line) for line in meter.stream.getvalue().splitlines()]
        self.assertEqual([row["event"] for row in rows], ["command_write_start", "command_write_complete"])
        self.assertTrue(all(row["raw_hex"] == command(0x82).hex() for row in rows))

    def test_short_hidraw_write_is_rejected(self):
        with patch("utils.fnb58_meter.device_paths", return_value=["/dev/hidraw6"]):
            meter = FNB58Meter("unused.jsonl", "/dev/hidraw6")
        meter.fd = 10
        with patch("utils.fnb58_meter.os.write", return_value=64):
            with self.assertRaisesRegex(RuntimeError, "Short FNB58 command write"):
                meter.write(0x83)

    def test_automatic_idle_settling_active_without_any_operator_input(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "session.json"
            session = run_manual_remote([sys.executable, "-c", REMOTE], io.StringIO(), "test",
                                        input_func=lambda prompt: self.fail("Unexpected operator prompt"),
                                        meter_path=path, meter=FakeMeter(), recommended_seconds=0.03,
                                        settling_seconds=0.02)
            self.assertEqual(session, json.loads(path.read_text()))
        self.assertEqual(session["state"], "completed")
        self.assertEqual(session["acquisition"], "fnb58_usb")
        self.assertEqual(session["meter_host"], "local")
        self.assertAlmostEqual(session["idle"]["mean_power_watts"], 2)
        self.assertAlmostEqual(session["inference"]["mean_power_watts"], 5)
        self.assertEqual(session["inference"]["completed_invocations"], 10)
        self.assertNotIn("iterations_per_second", session["idle"])
        self.assertIn("host_start", session["inference"])
        self.assertAlmostEqual(session["energy_summary"]["idle_subtracted_mwh_at_5_min"], 250)

    def test_remote_meter_report_identifies_host_and_network_clock_boundary(self):
        meter = FakeMeter()
        meter.host = "rigel"
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            session = run_manual_remote([sys.executable, "-c", REMOTE], io.StringIO(), "remote test",
                                        meter_path=Path(directory) / "meter.json", meter=meter,
                                        recommended_seconds=0.02, settling_seconds=0.01)
        self.assertEqual(session["state"], "completed")
        self.assertEqual(session["meter_host"], "rigel")
        self.assertIn("never compared", session["time_basis"])
        self.assertIn("network buffering", session["time_basis"])

    def test_acquisition_failure_preserves_idle_and_marks_session_incomplete(self):
        class BrokenMeter(FakeMeter):
            def reading(self, start, end):
                if self.readings:
                    raise RuntimeError("Disconnected meter")
                return super().reading(start, end)
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "session.json"
            with self.assertRaisesRegex(RuntimeError, "Disconnected"):
                run_manual_remote([sys.executable, "-c", REMOTE], io.StringIO(), "test",
                                  meter_path=path, meter=BrokenMeter(), recommended_seconds=0.03,
                                  settling_seconds=0)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["state"], "incomplete")
        self.assertAlmostEqual(saved["idle"]["mean_power_watts"], 2)


if __name__ == "__main__":
    unittest.main()
