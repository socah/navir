"""Reproducible small workloads and stop-button response measurements."""
import time
import queue
import threading
from pathlib import Path

import numpy as np

from utils.experiment_provenance import file_record, sample_record, write_json


def prepare_benchmark_execution(runner, inputs, require_graph=False):
    """Finish graph/eager parity checks before any benchmark or idle interval."""
    before = dict(getattr(runner, "execution_report", {"mode": "not_reported"}))
    calls = 0
    report = before
    if report.get("mode") == "parity_check":
        if not inputs:
            raise ValueError("Execution preflight requires cached inputs")
        remaining = report["required_batches"] - report["checked_batches"]
        for i in range(remaining):
            runner.predict(inputs[i % len(inputs)])
            calls += 1
            report = dict(runner.execution_report)
            if report.get("mode") != "parity_check":
                break
    if require_graph and (report.get("mode") != "graph_no_meta_optimizer" or
                          report.get("exact_logit_parity") is not True):
        raise ValueError(f"Required parity-checked quantized graph unavailable: {report}")
    return {"before": before, "after": report, "excluded_preflight_invocations": calls}


def select_runtime_subset(dataset, count, seed=42, manifest=None):
    if count <= 0:
        raise ValueError("Subset size must be positive")
    def identity(sample):
        return (sample["speaker"], sample.get("sample_group", ""), sample["sample"])
    available = {identity(sample): sample for sample in dataset.sample_idxs}
    index = file_record(dataset.idxs_path)
    if manifest and Path(manifest).exists():
        import json
        record = json.loads(Path(manifest).read_text())
        if record["index"]["sha256"] != index["sha256"]:
            raise ValueError("Subset manifest index hash differs from the current dataset")
        try:
            selected = [available[identity(sample)] for sample in record["samples"]]
        except KeyError as error:
            raise ValueError("Subset contains a recording outside the declared split") from error
    else:
        # Round-robin speakers; within each speaker alternate recording-duration
        # quantiles. This avoids the first-N-files single-speaker workload.
        buckets = {}
        for sample in available.values():
            group = dataset._resolve_sample_group(sample["speaker"], sample.get("sample_group", ""), sample["sample"])
            buckets.setdefault(sample["speaker"], []).append((group[dataset.video_key].shape[0], identity(sample), sample))
        rng = np.random.default_rng(seed)
        speakers = sorted(buckets)
        rng.shuffle(speakers)
        queues = {}
        for speaker in speakers:
            ordered = [item[2] for item in sorted(buckets[speaker], key=lambda item: (item[0], item[1]))]
            # Evenly spaced duration ranks, then fill any remaining ranks.
            ranks = list(dict.fromkeys(np.linspace(0, len(ordered) - 1, min(count, len(ordered)), dtype=int)))
            ranks.extend(i for i in range(len(ordered)) if i not in ranks)
            queues[speaker] = [ordered[i] for i in ranks]
        selected = []
        while len(selected) < min(count, len(available)):
            for speaker in speakers:
                if queues[speaker] and len(selected) < count:
                    selected.append(queues[speaker].pop(0))
        record = {"schema": 1, "index": index, "seed": seed, "selection": "speaker_round_robin_duration_quantiles",
                  "samples": [sample_record(sample) for sample in selected],
                  "privacy": "Private NAVIR recording IDs; do not publish unredacted."}
        if manifest:
            write_json(manifest, record)
    if not selected:
        raise ValueError("Runtime subset is empty")
    dataset.sample_idxs = selected
    return record


class StopToCommandMeasurements:
    def __init__(self, output=None, metadata=None):
        self.output = output
        self.metadata = metadata or {}
        self.trials = []

    def add(self, stop_at, ready_at=None, error=None, **details):
        ready_at = time.perf_counter() if ready_at is None else ready_at
        if ready_at < stop_at:
            raise ValueError("Command-ready time precedes stop-button time")
        self.trials.append({"stop_to_command_ms": (ready_at - stop_at) * 1000,
                            "success": error is None, "error": str(error) if error else None, **details})
        report = self.report()
        if self.output:
            write_json(self.output, report)
        return report

    def report(self):
        values = [trial["stop_to_command_ms"] for trial in self.trials if trial["success"]]
        return {"scope": "stop_button_event_to_inferred_command_ready", "metadata": self.metadata,
                "attempts": len(self.trials), "successful_trials": len(values),
                "failed_trials": len(self.trials) - len(values),
                "mean_ms": float(np.mean(values)) if values else None,
                "median_ms": float(np.median(values)) if values else None,
                "p95_ms": float(np.percentile(values, 95)) if values else None,
                "trials": self.trials}


class ManualMeterControl:
    """Line-based run/start/stop protocol, usable over SSH without a pseudo-TTY."""
    def __init__(self, stream):
        self.commands = queue.Queue()
        self.stop_request = None
        self.stop_request_perf_counter = None
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream):
        while True:
            line = stream.readline()
            if not line:
                self.commands.put(("eof", time.time(), time.perf_counter()))
                return
            self.commands.put((line.strip().lower(), time.time(), time.perf_counter()))

    def wait_for_run(self, on_event=None):
        command, timestamp, clock = self.commands.get()
        if command == "idle-start":
            if on_event:
                on_event({"event": "idle_measurement_start", "unix_seconds": timestamp, "perf_counter": clock})
            command, timestamp, stop_clock = self.commands.get()
            if command != "idle-stop":
                raise InterruptedError("Idle meter interval canceled or connection closed")
            if on_event:
                on_event({"event": "idle_measurement_end", "unix_seconds": timestamp,
                          "perf_counter": stop_clock, "duration_seconds": stop_clock - clock})
            command, _, _ = self.commands.get()
        if command != "run":
            raise InterruptedError("Meter session canceled before active settling")

    def _next_command(self, wait_seconds):
        # Blocking rather than polling keeps a paced loop from adding CPU wake-ups.
        return self.commands.get(timeout=wait_seconds) if wait_seconds > 0 else self.commands.get_nowait()

    def settling_command(self, wait_seconds=0):
        try:
            command, _, _ = self._next_command(wait_seconds)
        except queue.Empty:
            return None
        if command in ("stop", "eof"):
            raise InterruptedError("Meter session canceled before measurement")
        if command != "start":
            raise ValueError(f"Expected start command, got {command!r}")
        return command

    def should_stop(self, wait_seconds=0):
        try:
            command, timestamp, clock = self._next_command(wait_seconds)
        except queue.Empty:
            return False
        if command == "eof":
            raise InterruptedError("Operator connection closed during measurement; interval invalid")
        if command != "stop":
            raise ValueError(f"Expected stop command, got {command!r}")
        self.stop_request = timestamp
        self.stop_request_perf_counter = clock
        return True


def measure_forward_calls(predict, inputs, iterations, warmup=50, duration_seconds=None, on_measurement_event=None,
                          manual_control=None, periods=None):
    """Time calls in a loop. periods, if given, holds each input's start-to-start time in seconds.

    Without periods the calls run back to back. With them the loop sleeps between calls; a call
    that overruns its slot counts as a missed deadline and the schedule restarts from its end.
    """
    if not inputs or iterations <= 0 or warmup < 0 or (duration_seconds is not None and duration_seconds <= 0):
        raise ValueError("Invalid neural benchmark workload/count/duration")
    if periods is not None and (len(periods) != len(inputs) or any(period <= 0 for period in periods)):
        raise ValueError("Pacing needs one positive period per input")
    def remaining(deadline):
        return max(0, deadline - time.perf_counter()) if periods is not None else 0
    def event(name, **details):
        if on_measurement_event:
            on_measurement_event({"event": name, "unix_seconds": time.time(), **details})
    event("warmup_start", warmup_invocations=warmup)
    for index in range(warmup):
        predict(inputs[index % len(inputs)])
    event("warmup_complete", completed_warmup_invocations=warmup,
          operator_controlled=manual_control is not None)
    if manual_control is not None:
        manual_control.wait_for_run(on_measurement_event)
        event("settling_start")
        settling_count = 0
        deadline = time.perf_counter() if periods is not None else 0
        while manual_control.settling_command(remaining(deadline)) != "start":
            predict(inputs[settling_count % len(inputs)])
            if periods is not None:
                deadline = max(deadline + periods[settling_count % len(inputs)], time.perf_counter())
            settling_count += 1
        event("settling_end", excluded_invocations=settling_count)
    latencies, completions, count, missed = [], [], 0, 0
    wall_start = deadline = time.perf_counter()
    if on_measurement_event:
        on_measurement_event({"event": "measurement_start", "unix_seconds": time.time(),
                              "perf_counter": wall_start})
    while manual_control is not None or count == 0 or (count < iterations if duration_seconds is None else time.perf_counter() - wall_start < duration_seconds):
        started = time.perf_counter()
        predict(inputs[count % len(inputs)])
        finished = time.perf_counter()
        latencies.append((finished - started) * 1000)
        if manual_control is not None:
            completions.append(finished)
        if periods is not None:
            deadline += periods[count % len(inputs)]
            if finished > deadline:
                missed += 1
                deadline = finished
        count += 1
        if manual_control is not None:
            if manual_control.should_stop(remaining(deadline)):
                break
        elif periods is not None:
            time.sleep(remaining(deadline))
    wall_end = time.perf_counter()
    if on_measurement_event:
        end = {"event": "measurement_end", "unix_seconds": time.time(),
               "perf_counter": wall_end, "completed_invocations": count}
        if periods is not None:
            end["missed_deadlines"] = missed
        stop_clock = getattr(manual_control, "stop_request_perf_counter", None)
        if stop_clock is not None:
            if stop_clock < wall_start:
                raise InterruptedError("Stop arrived before the inference interval began; interval invalid")
            end.update(stop_request_unix_seconds=manual_control.stop_request,
                       completed_invocations_by_stop_request=sum(value <= stop_clock for value in completions),
                       seconds_to_stop_request=stop_clock - wall_start,
                       drain_seconds=wall_end - stop_clock)
        on_measurement_event(end)
        if manual_control is not None:
            on_measurement_event({"event": "operator_stop", "unix_seconds": manual_control.stop_request,
                                  "note": "Stop is applied after the in-flight invocation completes."})
    return latencies, wall_end - wall_start
