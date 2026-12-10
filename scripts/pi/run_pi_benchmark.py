"""Run a neural benchmark with declared, one-second Pi telemetry sampling."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def telemetry(pid):
    values = {"wall_time": time.time(), "pid": pid}
    paths = {"temperature_millidegrees": "/sys/class/thermal/thermal_zone0/temp",
             "cpu0_frequency_khz": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
             "cpu_governor": "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
             "process_status": f"/proc/{pid}/status"}
    for name, path in paths.items():
        try:
            values[name] = Path(path).read_text().strip()
        except OSError:
            values[name] = None
    try:
        values["throttled"] = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        values["throttled"] = None
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.benchmark_args[1:] if args.benchmark_args[:1] == ["--"] else args.benchmark_args
    output = Path(args.output)
    if output.exists():
        raise SystemExit("Refusing existing benchmark output")
    source = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(source / "benchmarking/benchmark_runtime.py"), *arguments, "--output", str(output)]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2")
    with Path(str(output) + ".telemetry.jsonl").open("x") as stream:
        process = subprocess.Popen(command, env=environment)
        while process.poll() is None:
            stream.write(json.dumps(telemetry(process.pid)) + "\n")
            stream.flush()
            time.sleep(1)
        code = process.wait()
    Path(str(output) + ".hardware.json").write_text(json.dumps({
        "platform": platform.platform(), "machine": platform.machine(), "python": sys.version,
        "command": command, "exit_code": code, "telemetry_interval_seconds": 1,
        "scope_note": "Telemetry starts before model loading; benchmark start/end events define the measured interval. External meter acquisition, if enabled, is collected by the SSH controller in a separate linked meter report/trace.",
    }, indent=2) + "\n")
    raise SystemExit(code)
