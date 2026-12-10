import io
import json
import sys
import time
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from utils.runtime_measurements import ManualMeterControl, measure_forward_calls
from scripts.pi.pi_experiments import (run_manual_remote, meter_next_action, meter_reading,
                                    meter_energy_summary, read_meter_mwh, stop_with_notification, operator_timestamp)


class ManualMeterTests(unittest.TestCase):
    def test_idle_and_settling_are_not_measured(self):
        calls, events = [], []
        class Control:
            stop_request = 123.0
            def __init__(self):
                self.settling = iter((None, None, "start"))
                self.measured = 0
            def wait_for_run(self, on_event=None):
                pass
            def settling_command(self, wait_seconds=0):
                return next(self.settling)
            def should_stop(self, wait_seconds=0):
                self.measured += 1
                return self.measured == 3
        def event(value):
            events.append((value, len(calls)))
        latencies, _ = measure_forward_calls(calls.append, ["a", "b"], iterations=1,
                                            warmup=2, duration_seconds=0.001,
                                            on_measurement_event=event, manual_control=Control())
        self.assertEqual(len(latencies), 3)  # operator stop overrides count/duration
        self.assertEqual(len(calls), 7)      # 2 warmup + 2 settling + 3 measured
        by_name = {value["event"]: (value, count) for value, count in events}
        self.assertEqual(by_name["warmup_complete"][1], 2)
        self.assertEqual(by_name["measurement_start"][1], 4)
        self.assertEqual(by_name["measurement_end"][1], 7)
        self.assertEqual(by_name["settling_end"][0]["excluded_invocations"], 2)
        self.assertEqual(by_name["measurement_end"][0]["completed_invocations"], 3)

    def test_line_protocol_and_eof_invalidate_unfinished_measurement(self):
        control = ManualMeterControl(io.StringIO("run\nstart\nstop\n"))
        control.wait_for_run()
        deadline = time.monotonic() + 1
        while control.settling_command() is None:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)
        while not control.should_stop():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)
        self.assertIsNotNone(control.stop_request)
        with self.assertRaises(InterruptedError):
            control.should_stop()
        closed = ManualMeterControl(io.StringIO(""))
        with self.assertRaises(InterruptedError):
            closed.wait_for_run()

    def test_idle_protocol_waits_without_inference_and_records_both_markers(self):
        control = ManualMeterControl(io.StringIO("idle-start\nidle-stop\nrun\nstart\nstop\n"))
        events = []
        control.wait_for_run(events.append)
        self.assertEqual([event["event"] for event in events], ["idle_measurement_start", "idle_measurement_end"])
        self.assertGreaterEqual(events[-1]["duration_seconds"], 0)

    def test_inflight_call_after_stop_is_not_counted_for_meter_throughput(self):
        class Control:
            stop_request = 1000
            stop_request_perf_counter = 103.5
            def __init__(self): self.calls = 0
            def wait_for_run(self, on_event=None): pass
            def settling_command(self, wait_seconds=0): return "start"
            def should_stop(self, wait_seconds=0):
                self.calls += 1
                return self.calls == 2
        events = []
        with patch("utils.runtime_measurements.time.perf_counter", side_effect=[100, 101, 102, 103, 104, 105]):
            measure_forward_calls(lambda value: None, ["input"], 1, warmup=0,
                                  manual_control=Control(), on_measurement_event=events.append)
        end = next(event for event in events if event["event"] == "measurement_end")
        self.assertEqual(end["completed_invocations"], 2)
        self.assertEqual(end["completed_invocations_by_stop_request"], 1)
        self.assertEqual(end["seconds_to_stop_request"], 3.5)
        self.assertEqual(end["drain_seconds"], 1.5)

    def test_local_console_drives_remote_markers_without_tty_or_meter(self):
        code = '''
import json, sys
def event(name, **kw): print(json.dumps(dict(event=name, **kw)), flush=True)
event("warmup_complete")
assert sys.stdin.readline().strip() == "run"
event("settling_start")
assert sys.stdin.readline().strip() == "start"
event("measurement_start", unix_seconds=1.0)
assert sys.stdin.readline().strip() == "stop"
event("measurement_end", unix_seconds=2.0, completed_invocations=10)
'''
        log = io.StringIO()
        prompts = []
        replies = iter(("s", "", "", "", "12.5"))
        def operator(prompt):
            prompts.append(prompt)
            return next(replies)
        with patch("builtins.print"):
            session = run_manual_remote([sys.executable, "-c", code], log, "test model", operator)
        self.assertEqual(len(prompts), 5)
        self.assertTrue(session["idle"]["skipped"])
        self.assertEqual(session["inference"]["measured_mwh"], 12.5)
        self.assertIsNone(session["energy_summary"]["idle_subtracted_mwh_at_5_min"])
        recorded = [json.loads(line)["event"] for line in log.getvalue().splitlines()]
        self.assertEqual(recorded, ["warmup_complete", "settling_start", "measurement_start", "measurement_end"])

    def test_idle_energy_duration_normalization_and_active_throughput(self):
        start = {"unix_seconds": 1000, "monotonic_seconds": 10}
        end = {"unix_seconds": 1600, "monotonic_seconds": 610}
        idle = meter_reading(start, end, 20)
        active = meter_reading(start, end, 50, 1200)
        self.assertEqual(idle["mwh_at_5_min"], 10)
        self.assertNotIn("iterations_per_second", idle)
        self.assertAlmostEqual(idle["mean_power_watts"], 0.12)
        self.assertEqual(active["mwh_at_5_min"], 25)
        self.assertEqual(active["iterations_per_second"], 2)
        self.assertAlmostEqual(active["total_joules_per_invocation"], 0.15)
        summary = meter_energy_summary(idle, active)
        self.assertAlmostEqual(summary["idle_subtracted_mwh_at_5_min"], 15)
        self.assertAlmostEqual(summary["idle_subtracted_joules_per_invocation"], 0.09)
        missing_idle = meter_reading(start, end, None)
        self.assertIsNone(meter_energy_summary(missing_idle, active)["idle_subtracted_joules_per_invocation"])
        with self.assertRaises(ValueError):
            meter_reading(start, start, 1)

    def test_mwh_entry_rejects_nan_negative_and_allows_blank_idle(self):
        replies = iter(("nan", "inf", "-1", "abc", "12.25"))
        with patch("builtins.print"):
            self.assertEqual(read_meter_mwh("mWh", input_func=lambda prompt: next(replies)), 12.25)
        self.assertIsNone(read_meter_mwh("mWh", allow_blank=True, input_func=lambda prompt: ""))

    def test_five_minute_notification_does_not_stop_automatically(self):
        start = operator_timestamp()
        def stop(prompt):
            time.sleep(0.06)
            return ""
        with patch("builtins.print") as output:
            end = stop_with_notification("stop", start, "IDLE", 0.01, stop)
        self.assertGreaterEqual(end["monotonic_seconds"] - start["monotonic_seconds"], 0.06)
        self.assertTrue(any("have passed" in str(call) for call in output.call_args_list))

    def test_full_idle_and_inference_protocol_logs_mwh_and_stop_count(self):
        code = '''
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
        replies = iter(("", "", "5", "", "", "", "20"))
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "session.meter.json"
            result = run_manual_remote([sys.executable, "-c", code], io.StringIO(), "test",
                                       lambda prompt: next(replies), meter_path=path)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["state"], "completed")
        self.assertEqual(saved["idle"]["measured_mwh"], 5)
        self.assertEqual(saved["inference"]["measured_mwh"], 20)
        self.assertEqual(saved["inference"]["completed_invocations"], 10)
        self.assertNotIn("iterations_per_second", saved["idle"])
        self.assertEqual(result, saved)

    def test_repeat_next_skip_and_quit_choices(self):
        for choice in ("r", "n", "s", "q", ""):
            self.assertEqual(meter_next_action(lambda prompt: choice), choice or "n")


if __name__ == "__main__":
    unittest.main()
