#!/usr/bin/env python3
"""Prepare deployment bundles and run timing and energy measurements on the Raspberry Pi over SSH.

scripts/experiments.py drives this for all models. A bundle holds the checkpoint, the exported
or converted models and a 12-recording cached workload, so the Pi needs no dataset. A job uploads
the source and bundle, runs the benchmark, and records the FNB58 meter from the workstation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import uuid
import queue
import threading
import time
import math
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from utils.checkpoint_lineage import best_checkpoint
from utils.experiment_provenance import training_signature, sha256_file, recipe_signature_without_caching
from utils.experiment_provenance import write_json
from utils.fnb58_meter import FNB58Meter
from utils.ssh_fnb58_meter import SSHFNB58Meter
from utils.measurement_scope import is_visual_measurement


def evaluation_checkpoint(run_dir):
    """Lowest-score best checkpoint of a run, or its immediate quantized checkpoint."""
    best = best_checkpoint(run_dir / "checkpoints")
    if best is not None:
        return best
    immediate = run_dir / "checkpoints/quantized_only"
    return immediate if (immediate / "model.keras").is_file() and (immediate / "predictor_q.keras").is_file() else None


def run_seed(run_dir):
    metadata = run_dir / "run_metadata.json"
    if metadata.exists():
        return int(json.loads(metadata.read_text()).get("seed", 42))
    match = re.search(r"_seed(\d+)(?:_|$)", run_dir.name)
    return int(match.group(1)) if match else 42


def training_completed(run_dir):
    status = run_dir / "training_status.json"
    return status.exists() and json.loads(status.read_text()).get("status") == "completed"


def ensure_pi_idle(host):
    """Refuse to measure while another model process runs on the Pi; nothing is stopped."""
    code = """from pathlib import Path
names = {'train_sentence_pred.py','live_demo.py','run_pi_benchmark.py','benchmark_runtime.py',
         'evaluate_runtime_variants.py','evaluate_on_akd1000.py','evaluate_converted_model.py'}
for p in Path('/proc').iterdir():
    if not p.name.isdigit(): continue
    try: args = [v.decode(errors='replace') for v in (p/'cmdline').read_bytes().split(b'\\0') if v]
    except OSError: continue
    if names & {Path(v).name for v in args}:
        raise SystemExit('Pi has another model process, PID '+p.name+'; no processes were stopped')
"""
    run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, shlex.join(["python3", "-c", code])])


def run(command, **kwargs):
    print(shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=True, **kwargs)


def operator_timestamp():
    return {"unix_seconds": time.time(), "monotonic_seconds": time.perf_counter()}


def open_meter(args, trace_path):
    host = getattr(args, "meter_host", "local")
    if host == "local":
        return FNB58Meter(trace_path, args.meter_device)
    return SSHFNB58Meter(trace_path, host, args.meter_device,
                         python=getattr(args, "meter_python", "python3"))


def read_meter_mwh(prompt, allow_blank=False, input_func=input):
    while True:
        text = input_func(prompt).strip()
        if not text and allow_blank:
            return None
        try:
            value = float(text)
            if math.isfinite(value) and value >= 0:
                return value
        except ValueError:
            pass
        print("Enter a finite, nonnegative mWh reading" + (", or leave blank." if allow_blank else "."))


def meter_reading(start, end, measured_mwh, invocations=None, recommended_seconds=300):
    duration = end["monotonic_seconds"] - start["monotonic_seconds"]
    if duration <= 0:
        raise ValueError("Meter interval must have positive duration")
    result = {"operator_start": start, "operator_stop": end, "duration_seconds": duration,
              "measured_mwh": measured_mwh, "mwh_at_5_min": None if measured_mwh is None else measured_mwh * 300 / duration,
              "mean_power_watts": None if measured_mwh is None else measured_mwh * 3.6 / duration,
              "recommended_seconds": recommended_seconds, "minimum_duration_reached": duration >= recommended_seconds}
    if invocations is not None:
        result.update(completed_invocations=invocations, iterations_per_second=invocations / duration,
                      total_joules_per_invocation=None if not invocations or measured_mwh is None else measured_mwh * 3.6 / invocations)
    return result


def meter_energy_summary(idle, active):
    idle_w = idle.get("mean_power_watts") if idle else None
    return {"idle_subtracted_mwh_at_5_min": None if idle_w is None else active["mwh_at_5_min"] - idle_w * 300 / 3.6,
            "idle_subtracted_joules_per_invocation": None if idle_w is None or not active["completed_invocations"] else
            (active["measured_mwh"] * 3.6 - idle_w * active["duration_seconds"]) / active["completed_invocations"],
            "note": "No idle value is assumed or automatically reused when skipped/blank. Negative incremental values are retained."}


def stop_with_notification(prompt, start, phase, recommended_seconds, input_func=input):
    """A background bell/message fires even while the terminal waits for Stop."""
    def notify():
        print(f"\n\a{phase}: {recommended_seconds:g} seconds have passed. You may press STOP on the meter and Enter here now.\n", flush=True)
    timer = threading.Timer(max(0, recommended_seconds - (time.perf_counter() - start["monotonic_seconds"])), notify)
    timer.daemon = True
    timer.start()
    try:
        input_func(prompt)
        return operator_timestamp()
    finally:
        timer.cancel()


def run_manual_remote(command, log, description, input_func=input, meter_path=None, metadata=None, recommended_seconds=300,
                      meter=None, settling_seconds=30):
    """Drive the shared SSH phase protocol using operator input or an FNB58 trace."""
    print(f"\n=== EXTERNAL METER SESSION: {description} ===", flush=True)
    print("Loading the model and warming up; " + ("FNB58 acquisition is automatic." if meter else "power acquisition is operator-controlled."), flush=True)
    session = {"schema": 1, "description": description, "metadata": metadata or {}, "state": "in_progress",
               "idle": None, "inference": None, "recommended_seconds": recommended_seconds,
               "time_basis": "Local operator Enter timestamps/monotonic intervals approximate external-device button presses. Pi markers are retained separately; this is not hardware synchronization.",
                "normalization": "mWh@5min = measured mWh * 300 / actual operator interval seconds; a normalized mean-power value, not a separate exact-five-minute measurement."}
    if meter:
        session.update(acquisition="fnb58_usb", raw_trace=meter.trace_path.name, device=meter.device,
                       meter_host=getattr(meter, "host", "local"),
                       settling_seconds=settling_seconds,
                       time_basis="Host monotonic USB packet receipt timestamps and local SSH command-send intervals. Four samples per packet are averaged; nominal device sample times are not assumed. USB buffering and SSH latency remain; Pi markers are retained separately. Not hardware synchronization.",
                        normalization="mWh@5min = integrated mWh * 300 / actual host interval seconds")
        if getattr(meter, "host", "local") != "local":
            session["time_basis"] = ("Controller monotonic SSH receipt timestamps and local SSH command-send intervals. "
                                     "USB receipt timestamps on the meter host are retained separately and never compared "
                                     "with controller monotonic clocks. USB/SSH/network buffering adds timing uncertainty; "
                                     "not hardware synchronization.")
    if meter_path and Path(meter_path).exists():
        raise ValueError(f"Refusing existing meter record: {meter_path}")
    def save():
        if meter_path:
            write_json(meter_path, session)
    save()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    events = queue.Queue()

    def output_reader():
        for line in process.stdout:
            log.write(line)
            log.flush()
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict) and value.get("event"):
                events.put(value)
        events.put({"event": "process_exit", "returncode": process.wait()})

    reader = threading.Thread(target=output_reader, daemon=True)
    reader.start()

    def wait_for(name):
        while True:
            if meter:
                meter.check()
            try:
                event = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if event["event"] == name:
                return event
            if event["event"] == "process_exit":
                raise subprocess.CalledProcessError(event["returncode"] or 1, command)

    def send(command_name):
        process.stdin.write(command_name + "\n")
        process.stdin.flush()

    def automatic_wait(start, seconds):
        deadline = start["monotonic_seconds"] + seconds
        while time.perf_counter() < deadline:
            meter.check()
            if process.poll() is not None:
                raise subprocess.CalledProcessError(process.returncode or 1, command)
            time.sleep(min(0.1, max(0, deadline - time.perf_counter())))
        return operator_timestamp()

    try:
        wait_for("warmup_complete")
        print(f"\aWARMUP COMPLETE — {description}\nModel is loaded and idle. " +
              ("Automatic loaded-idle measurement starts now." if meter else "Idle measurement comes first (optional)."), flush=True)
        while not meter:
            idle_choice = input_func("Press START/reset on your meter and Enter here to START IDLE measurement, or type s to skip: ").strip().lower()
            if idle_choice in ("", "s"):
                break
            print("Press Enter to start idle, or s to skip it.")
        if meter:
            idle_choice = ""
        if idle_choice == "s":
            session["idle"] = {"skipped": True, "measured_mwh": None, "mwh_at_5_min": None, "mean_power_watts": None}
            save()
        else:
            idle_start = operator_timestamp()
            send("idle-start")
            print(f"IDLE meter START recorded at {idle_start['unix_seconds']:.6f}; " +
                  (f"automatic stop after {recommended_seconds:g} s." if meter else f"notification after {recommended_seconds:g} s."), flush=True)
            session["idle"] = {"skipped": False, "operator_start": idle_start}
            save()
            idle_pi_start = wait_for("idle_measurement_start")
            idle_stop = automatic_wait(idle_start, recommended_seconds) if meter else stop_with_notification(
                "Press STOP on your meter and Enter here together to STOP IDLE measurement: ",
                idle_start, "LOADED-IDLE", recommended_seconds, input_func)
            send("idle-stop")
            print(f"IDLE meter STOP recorded at {idle_stop['unix_seconds']:.6f}.", flush=True)
            session["idle"]["operator_stop"] = idle_stop
            save()
            idle_pi_end = wait_for("idle_measurement_end")
            trace_reading = meter.reading(idle_start, idle_stop) if meter else {}
            reading = trace_reading["measured_mwh"] if meter else read_meter_mwh("Enter the measured IDLE mWh (blank = no idle energy recorded): ", True, input_func)
            session["idle"] = dict(meter_reading(idle_start, idle_stop, reading, recommended_seconds=recommended_seconds),
                                    skipped=False, pi_start=idle_pi_start, pi_end=idle_pi_end)
            session["idle"].update(trace_reading)
            save()
            if reading is not None:
                print(f"Idle: {session['idle']['duration_seconds']:.2f} s; {reading:g} mWh; {session['idle']['mwh_at_5_min']:.4f} mWh@5min.", flush=True)
        if not meter:
            input_func("Press Enter to start continuous untimed inference for settling: ")
        send("run")
        wait_for("settling_start")
        print("INFERENCE RUNNING (settling, excluded from measurement). " +
              (f"Settling for {settling_seconds:g} s." if meter else "Wait for stable power/temperature."), flush=True)
        if meter:
            automatic_wait(operator_timestamp(), settling_seconds)
        else:
            input_func("Press START/reset on your meter and Enter here together to START INFERENCE measurement: ")
        operator_start = operator_timestamp()
        send("start")
        print(f"INFERENCE meter START recorded at {operator_start['unix_seconds']:.6f}; " +
              (f"automatic stop after {recommended_seconds:g} s." if meter else f"notification after {recommended_seconds:g} s."), flush=True)
        session["inference"] = {"operator_start": operator_start}
        save()
        start = wait_for("measurement_start")
        print(f"MEASUREMENT ACTIVE — {description}\nPi start timestamp: {start['unix_seconds']:.6f}. " +
              ("Inference repeats until automatic Stop." if meter else "Inference repeats until you stop it."), flush=True)
        operator_stop = automatic_wait(operator_start, recommended_seconds) if meter else stop_with_notification(
            "Press STOP on your meter and Enter here together to STOP INFERENCE measurement: ",
            operator_start, "INFERENCE", recommended_seconds, input_func)
        send("stop")
        print(f"INFERENCE meter STOP recorded at {operator_stop['unix_seconds']:.6f}.", flush=True)
        session["inference"]["operator_stop"] = operator_stop
        save()
        end = wait_for("measurement_end")
        count = end.get("completed_invocations_by_stop_request", end["completed_invocations"])
        draining = end["completed_invocations"] - count
        print(f"STOPPED — {count} calls completed by Stop; {draining} draining calls excluded from meter throughput.\nPi final/drain timestamp: {end['unix_seconds']:.6f}. " +
              ("Integrating the retained meter trace..." if meter else "Save your meter reading/trace; collecting reports..."), flush=True)
        trace_reading = meter.reading(operator_start, operator_stop) if meter else {}
        reading = trace_reading["measured_mwh"] if meter else read_meter_mwh("Enter the measured INFERENCE mWh: ", input_func=input_func)
        session["inference"] = dict(meter_reading(operator_start, operator_stop, reading, count, recommended_seconds),
                                    pi_start=start, pi_end=end,
                                     invocation_count_basis="Completed by Pi receipt of Stop; excludes an in-flight drain call. Network/button timing uncertainty remains.")
        session["inference"].update(trace_reading)
        if meter:
            for phase in ("idle", "inference"):
                session[phase]["host_start"] = session[phase].pop("operator_start")
                session[phase]["host_stop"] = session[phase].pop("operator_stop")
            session["inference"]["invocation_count_basis"] = "Completed by Pi receipt of Stop; excludes an in-flight drain call. Energy uses host command-send boundaries; SSH/USB timing uncertainty remains."
        session["energy_summary"] = meter_energy_summary(session["idle"], session["inference"])
        save()
        process.stdin.close()
        code = process.wait()
        reader.join()
        process.stdout.close()
        if code:
            raise subprocess.CalledProcessError(code, command)
        session["state"] = "completed"
        save()
        active = session["inference"]
        print(f"Inference: {active['duration_seconds']:.2f} s; {active['completed_invocations']} calls; {active['iterations_per_second']:.4f} it/s; {active['measured_mwh']:g} mWh; {active['mwh_at_5_min']:.4f} mWh@5min.", flush=True)
        if not active["minimum_duration_reached"]:
            print(f"Warning: inference interval was shorter than the recommended {recommended_seconds:g} seconds.", flush=True)
        incremental = session["energy_summary"]["idle_subtracted_mwh_at_5_min"]
        print("Idle-subtracted energy unavailable (idle skipped/blank)." if incremental is None else
              f"Idle-subtracted: {incremental:.4f} mWh@5min (negative values are retained).", flush=True)
        return session
    except BaseException as error:
        session["state"] = "incomplete"
        session["error"] = str(error)
        try:
            send("stop")
            process.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        try:
            save()
        except OSError as save_error:
            print(f"Could not save incomplete meter record: {save_error}", file=sys.stderr)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)
        reader.join(timeout=2)
        if not reader.is_alive():
            process.stdout.close()
        raise


def meter_next_action(input_func=input):
    while True:
        action = input_func("[r] repeat this configuration, [n/Enter] next configuration, [s] skip to next model/command, [q] quit queue: ").strip().lower()
        if action in ("r", "n", "s", "q", ""):
            return action or "n"
        print("Choose r, n, s, q, or Enter.")


def remote(args, code, *values):
    # Arguments are quoted for the remote shell; never interpolate paths into code.
    command = shlex.join(["python3", "-c", code, *map(str, values)])
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                                    args.host, command], text=True).strip()


def workspace(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@:-]*", args.host):
        raise ValueError("Use an SSH host alias or simple user@host, not shell options")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.directory):
        raise ValueError("--directory must be a single folder name under the remote home")
    return remote(args, '''
from pathlib import Path
import sys
root = Path.home() / sys.argv[1]
if root.is_symlink():
    raise SystemExit("Refusing symlink workspace")
marker = root / ".navir-pi-workspace"
if marker.is_symlink():
    raise SystemExit("Refusing symlink ownership marker")
if root.exists() and (not marker.is_file() or marker.read_text() != "NAVIR Pi workspace v1\\n"):
    raise SystemExit("Existing folder is not owned by this tool; choose another PI_DIR. Nothing was deleted.")
root.mkdir(exist_ok=True)
if not marker.exists():
    marker.write_text("NAVIR Pi workspace v1\\n")
for name in ("incoming", "releases", "jobs", "results", "bootstrap", "environments", "cache", "python", "bin"):
    path = root / name
    if path.is_symlink():
        raise SystemExit("Refusing symlink subdirectory")
    path.mkdir(exist_ok=True)
print(root)
''', args.directory)


def file_manifest(directory):
    return {str(path.relative_to(directory)): sha256_file(path)
            for path in sorted(directory.rglob("*")) if path.is_file()}


def upload(args, root, directory, kind, name):
    files = file_manifest(directory)
    archive = directory.parent / f"{directory.name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for filename in files:
            tar.add(directory / filename, arcname=filename)
    destination = f"{root}/{kind}/{name}"
    # Only unique incoming archives are written; no rsync --delete or directory removal.
    incoming = f"{root}/incoming/{uuid.uuid4().hex}.tar.gz"
    run(["scp", "-q", str(archive), f"{args.host}:{incoming}"])
    remote(args, '''
import hashlib, json, sys, tarfile
from pathlib import Path
archive, destination = map(Path, sys.argv[1:3])
files = json.loads(sys.argv[3])
if destination.is_symlink():
    raise SystemExit("Refusing symlink destination")
if destination.exists():
    for name, digest in files.items():
        path = destination / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit("Existing destination differs; choose a new label. No files overwritten.")
else:
    destination.mkdir()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if member.name not in files or not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise SystemExit("Unsafe archive member")
        tar.extractall(destination, filter="data")
    for name, digest in files.items():
        if hashlib.sha256((destination / name).read_bytes()).hexdigest() != digest:
            raise SystemExit("Transferred file hash mismatch")
print(destination)
''', incoming, destination, json.dumps(files))
    return destination


def source_release(args, root):
    paths = [path for folder in ("models", "utils", "dataset", "scripts", "benchmarking")
             for path in (ROOT / folder).rglob("*.py")]
    paths += [ROOT / filename for filename in ("requirements-pi-neural.txt", "requirements.lock",
                                               "scripts/pi/setup_pi_environment.sh")]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    label = digest.hexdigest()[:20]
    source = Path(args.artifacts).resolve() / "pi/source" / label
    if not source.exists():
        source.mkdir(parents=True)
        for path in paths:
            target = source / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return upload(args, root, source, "releases", label)


@lru_cache(maxsize=None)
def completed_checkpoints(runs_root):
    """One read-only inventory per invocation, rather than rescanning per model."""
    candidates = {}
    for saved in runs_root.rglob("recipe.yaml"):
        if "provenance_inputs" in saved.parts or (saved.parent / "INVALIDATION.md").exists():
            continue
        checkpoint = evaluation_checkpoint(saved.parent)
        if checkpoint is None:
            continue
        actual = OmegaConf.to_container(OmegaConf.load(saved), resolve=True)
        key = (training_signature(actual), run_seed(saved.parent), (checkpoint / "predictor_q.keras").exists())
        if training_completed(saved.parent):
            candidates.setdefault(key, []).append(checkpoint)
    return candidates


def configuration(name, args):
    recipe = Path(args.recipe).resolve() if args.recipe else Path(args.artifacts).resolve() / "resolved-recipes" / f"{name}.yaml"
    if not recipe.is_file():
        raise ValueError(f"Missing recipe {recipe}; run make recipes first")
    config = OmegaConf.to_container(OmegaConf.load(recipe), resolve=True)
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).resolve()
    else:
        key = (training_signature(config), args.seed, recipe.stem.endswith("_qat"))
        candidates = completed_checkpoints(Path(args.artifacts).resolve() / "logs/runs").get(key, [])
        if not candidates:
            raise ValueError(f"No budget-completed seed-{args.seed} checkpoint for {name}. Training may still be pending.")
        # Prefer the newest completed continuation, not condition-wise best results.
        checkpoint = max(candidates, key=lambda path: path.parent.parent.name)
    if not (checkpoint / "model.keras").is_file():
        raise ValueError(f"Expected checkpoint directory with model.keras: {checkpoint}")
    return recipe, config, checkpoint


def cached_visual_bundle_reuse_signature(config):
    """Equivalent V/AV frozen neural inputs, not training/application reuse."""
    config = json.loads(json.dumps(config))
    data = config.get("data_params", {})
    if data.get("use_video") is not True or not isinstance(data.get("use_audio"), bool):
        return None
    if data.get("audio_window_count_policy") not in (None, "legacy_fixed_75", "video_length"):
        return None
    # With video enabled, both A/V alignment and window counts follow the
    # actual framed video, regardless of the audio-only count policy.
    # Loader parallelism cannot change an already frozen cached workload.
    # Keep all visual geometry, paths, augmentation and model settings strict.
    for key in ("audio_window_count_policy", "num_parallel_calls", "prefetch_buffer_size"):
        data.pop(key, None)
    data.setdefault("audio_window_reference_size", None)  # Absent and explicit default are equivalent.
    return recipe_signature_without_caching(config)


def bundle_identity(recipe, checkpoint, samples, seed, snr_db, backends):
    config = OmegaConf.to_container(OmegaConf.load(recipe), resolve=True)
    return {"checkpoint": str(checkpoint), "checkpoint_hashes": {
        p.name: sha256_file(p) for p in checkpoint.glob("*.keras")},
        "recipe_sha256": sha256_file(recipe),
        "recipe_match_sha256": recipe_signature_without_caching(config),
        "recipe_visual_reuse_sha256": cached_visual_bundle_reuse_signature(config), "samples": samples,
        "seed": seed, "snr_db": snr_db, "backends": backends}


def bundle_identities_match(saved, requested, recipe_snapshot=None):
    """Reuse cache-only changes and equivalent frozen V/AV inputs.

    Legacy bundle identities contain only the byte hash. If that differs, derive
    the semantic signature from the archived recipe, first verifying its hash.
    Never substitute a current mutable resolved recipe for missing old evidence.
    """
    recipe_fields = {"recipe_sha256", "recipe_match_sha256", "recipe_video_only_reuse_sha256", "recipe_visual_reuse_sha256"}
    if ({k: v for k, v in saved.items() if k not in recipe_fields}
            != {k: v for k, v in requested.items() if k not in recipe_fields}):
        return False
    if saved.get("recipe_sha256") == requested.get("recipe_sha256"):
        return True
    signature = saved.get("recipe_match_sha256")
    video_signature = saved.get("recipe_visual_reuse_sha256") or saved.get("recipe_video_only_reuse_sha256")
    if signature is not None and signature == requested.get("recipe_match_sha256"):
        return True
    if video_signature is not None and video_signature == requested.get("recipe_visual_reuse_sha256"):
        return True
    # Legacy identities need a verified immutable snapshot to establish either
    # form of equivalence. Never manufacture old settings from today's recipe.
    if recipe_snapshot is not None and (signature is None or video_signature is None):
        path = Path(recipe_snapshot)
        try:
            if not path.is_file() or sha256_file(path) != saved.get("recipe_sha256"):
                return False
            config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            signature = recipe_signature_without_caching(config)
            video_signature = cached_visual_bundle_reuse_signature(config)
        except (OSError, ValueError, TypeError):
            return False
    return ((signature is not None and signature == requested.get("recipe_match_sha256"))
            or (video_signature is not None and video_signature == requested.get("recipe_visual_reuse_sha256")))


def prepare(args, name):
    recipe, config, checkpoint = configuration(name, args)
    label = args.label or f"{name}_s{args.seed}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
        raise ValueError("Use a simple unique LABEL")
    bundle = Path(args.artifacts).resolve() / "pi/bundles" / label
    backends = (getattr(args, "prepare_backends", None) or args.backends).split()
    target = config["model"]["_target_"]
    if target not in ("models.efficient_avsr.EfficientAVSR", "models.modular_model.ModularModel") and any(backend in ("fp32", "int8") for backend in backends):
        raise ValueError("FP32/INT8 TFLite automation supports EfficientAVSR and float ModularModel recipes only")
    if config["data_params"].get("concat_modalities", False) and any(backend in ("fp32", "int8") for backend in backends):
        raise ValueError("TFLite export requires separate (video, audio) inputs")
    if config.get("model", {}).get("fusion_mode", "concat") != "concat" and any(b in ("host-snn", "akida") for b in backends):
        raise ValueError("Component backend requires the exact supported concat graph")
    identity = bundle_identity(recipe, checkpoint, args.samples, args.seed, args.snr_db, backends)
    if bundle.exists():
        if not (bundle / "bundle.json").exists() or not bundle_identities_match(
                json.loads((bundle / "bundle.json").read_text()), identity, bundle / "recipe.yaml"):
            raise ValueError("Bundle exists with different/incomplete settings; choose a new LABEL. No files overwritten.")
        return label, bundle
    bundle.mkdir(parents=True)
    shutil.copy2(recipe, bundle / "recipe.yaml")
    model = bundle / "checkpoint"
    model.mkdir()
    for path in checkpoint.glob("*.keras"):
        shutil.copy2(path, model / path.name)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2")
    pack = [sys.executable, str(ROOT / "scripts/pi/prepare_runtime_subset.py"), "--recipe", str(recipe),
            "--output", str(bundle / "workload"), "--samples", str(args.samples), "--seed", str(args.seed)]
    if args.snr_db is not None:
        pack += ["--snr-db", str(args.snr_db)]
    run(pack, env=env)
    for backend in backends:
        if backend in ("fp32", "int8"):
            run([sys.executable, str(ROOT / "scripts/deployment/export_tflite.py"), "--recipe", str(recipe),
                 "--checkpoint", str(checkpoint), "--output", str(bundle / f"model_{backend}.tflite"),
                 "--precision", backend, "--representative-batches", str(args.representative_batches)], env=env)
    if any(backend in ("host-snn", "akida") for backend in backends):
        run([sys.executable, str(ROOT / "scripts/deployment/convert_pi_components.py"),
             "--checkpoint", str(model)], env=env)
    grammar = ROOT / ("NAVIR_dataset/parsed_command_words_NAVIR.txt" if "navir" in name else "GRID_dataset/parsed_command_words_GRID.txt")
    shutil.copy2(grammar, bundle / "grammar.txt")
    (bundle / "bundle.json").write_text(json.dumps(identity, indent=2) + "\n")
    return label, bundle


def setup(args):
    root = workspace(args)
    source = source_release(args, root)
    command = shlex.join(["bash", f"{source}/scripts/pi/setup_pi_environment.sh", root, source])
    run(["ssh", "-o", "BatchMode=yes", args.host, command])
    # Bundles are not provisioned here: each measurement job uploads its own.
    print(f"Pi environment ready at {root}")


def test_model(args):
    if args.manual_meter and not sys.stdin.isatty():
        raise ValueError("Manual meter mode requires an interactive local terminal; run make pi-meter-model in your terminal")
    automatic_meter = getattr(args, "fnb58_meter", False)
    if automatic_meter:
        # Fail before conversion/transfer if the host cannot acquire the meter.
        preflight = Path(args.artifacts).resolve() / "benchmarks/pi"
        preflight.mkdir(parents=True, exist_ok=True)
        with open_meter(args, preflight / f"fnb58-preflight-{uuid.uuid4().hex[:8]}.jsonl") as meter:
            # Never close preflight and then reinitialize before a trial:
            # some FNB58 firmware wedges after that idle/reopen gap.
            return _test_model(args, meter)
    return _test_model(args)


def _test_model(args, meter=None):
    automatic_meter = meter is not None
    root = workspace(args)
    state = json.loads(remote(args, "from pathlib import Path; import sys; p=Path(sys.argv[1])/'environment.json'; assert p.is_file(), 'Run make pi-setup first'; print(p.read_text())", root))
    # New source snapshots are immutable; existing release directories are retained.
    state["source"] = source_release(args, root)
    label, bundle = prepare(args, args.model)
    remote_bundle = upload(args, root, bundle, "jobs", label)
    results = Path(args.results_dir).resolve() if getattr(args, "results_dir", None) else Path(args.artifacts).resolve() / "benchmarks/pi"
    results.mkdir(parents=True, exist_ok=True)
    precision_labels = {}
    if any(backend in ("fp32", "int8") for backend in args.backends.split()):
        probe = f"{label}__parity__{uuid.uuid4().hex[:8]}"
        parity_output = f"{root}/results/{probe}.json"
        command = shlex.join([state["python"], f"{state['source']}/scripts/pi/check_pi_artifacts.py",
                              "--bundle", remote_bundle, "--output", parity_output])
        with (results / f"{probe}.log").open("w") as log:
            try:
                run(["ssh", "-o", "BatchMode=yes", args.host,
                     f"cd {shlex.quote(state['source'])} && env CUDA_VISIBLE_DEVICES='' {command}"], stdout=log, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                print(f"Artifact validation failed; retained log: {results / (probe + '.log')}", file=sys.stderr)
                raise
        run(["scp", "-q", f"{args.host}:{parity_output}", str(results / f"{probe}.json")])
        parity = json.loads((results / f"{probe}.json").read_text())
        for precision, audit in parity.get("variants", {}).items():
            internal = audit.get("internal_precision", "not audited")
            internal = "mixed INT8/FP32" if internal == "mixed_float_integer" else internal.upper()
            precision_labels[precision] = f"{precision.upper()} I/O; internal {internal}"
    for backend in args.backends.split():
        for threads in map(int, args.threads.split()):
            for scope in args.scopes.split():
                repeat = 1
                while args.manual_meter or repeat <= args.repeats:
                    trial = f"{label}__{backend}__{scope}__t{threads}__r{repeat}__{uuid.uuid4().hex[:8]}"
                    output = f"{root}/results/{trial}.json"
                    command = [state["python"], f"{state['source']}/scripts/pi/run_pi_benchmark.py", "--output", output, "--",
                               "--recipe", f"{remote_bundle}/recipe.yaml", "--workload", f"{remote_bundle}/workload/neural_inputs.npz",
                               "--measurement-scope", scope, "--num-threads", str(threads), "--samples", str(args.samples),
                               "--warmup", str(args.warmup), "--iterations", str(args.iterations), "--seed", str(args.seed)]
                    if backend in ("fp32", "int8"):
                        command += ["--tflite-model", f"{remote_bundle}/model_{backend}.tflite"]
                    else:
                        command += ["--checkpoint", f"{remote_bundle}/checkpoint"]
                        if backend == "qat":
                            command += ["--use-quantized-model", "--quantized-execution",
                                        getattr(args, "quantized_execution", "graph")]
                            if getattr(args, "require_quantized_graph", False):
                                command += ["--require-quantized-graph"]
                        elif backend in ("host-snn", "akida"):
                            command += ["--component-mode", "cpu" if backend == "host-snn" else "akida", "--cpu-backend", "legacy"]
                    if args.manual_meter or automatic_meter:
                        command += ["--manual-meter"]
                    elif args.seconds > 0:
                        command += ["--duration-seconds", str(args.seconds)]
                    if args.snr_db is not None:
                        command += ["--snr-db", str(args.snr_db)]
                    target_rate = getattr(args, "target_windows_per_second", None)
                    if target_rate is not None:
                        command += ["--target-windows-per-second", str(target_rate)]
                    component_only = getattr(args, "component_only", None)
                    if component_only:
                        command += ["--component-only", component_only]
                    if args.idle_w is not None and args.active_w is not None:
                        command += ["--idle-power-watts", str(args.idle_w), "--active-power-watts", str(args.active_w)]
                    remote_command = f"cd {shlex.quote(state['source'])} && " + shlex.join(["env", "CUDA_VISIBLE_DEVICES=", *command])
                    with (results / f"{trial}.log").open("w") as log:
                        try:
                            ssh = ["ssh", "-o", "BatchMode=yes", args.host, remote_command]
                            if automatic_meter:
                                meter.check()
                                meter.rotate_trace(results / f"{trial}.meter.jsonl")
                                run_manual_remote(ssh, log, f"{args.model} [{label}] | {precision_labels.get(backend, backend)} | {scope} | {threads} threads | repeat {repeat}",
                                                  meter_path=results / f"{trial}.meter.json",
                                                  metadata={"model": args.model, "backend": backend, "scope": scope,
                                                            "threads": threads, "repeat": repeat, "trial": trial, "benchmark_json": f"{trial}.json",
                                                            "target_windows_per_second": target_rate,
                                                            "component_only": component_only},
                                                  recommended_seconds=args.meter_seconds, meter=meter,
                                                  settling_seconds=args.meter_settling_seconds)
                            elif args.manual_meter:
                                run_manual_remote(ssh, log, f"{args.model} [{label}] | {precision_labels.get(backend, backend)} | {scope} | {threads} threads | repeat {repeat}",
                                                  meter_path=results / f"{trial}.meter.json",
                                                  metadata={"model": args.model, "backend": backend, "scope": scope,
                                                            "threads": threads, "repeat": repeat, "trial": trial, "benchmark_json": f"{trial}.json"},
                                                  recommended_seconds=args.meter_seconds)
                            else:
                                run(ssh, stdout=log, stderr=subprocess.STDOUT)
                        except subprocess.CalledProcessError:
                            print(f"Remote benchmark failed; retained log: {results / (trial + '.log')}", file=sys.stderr)
                            raise
                    run(["scp", "-q", f"{args.host}:{output}", str(results / f"{trial}.json")])
                    for suffix in (".telemetry.jsonl", ".hardware.json"):
                        run(["scp", "-q", f"{args.host}:{output}{suffix}", str(results / f"{trial}.json{suffix}")])
                    (results / f"{trial}.deployment.json").write_text(json.dumps({"environment": state,
                         "host": args.host, "directory": args.directory,
                        "meter_host": getattr(args, "meter_host", "local") if automatic_meter else None,
                        "representative_batches": args.representative_batches,
                        "bundle": json.loads((bundle / "bundle.json").read_text()), "remote_command": remote_command,
                        "meter_report": f"{trial}.meter.json" if args.manual_meter or automatic_meter else None,
                        "power_note": "Automatically integrated FNB58 host-receipt trace; see meter report for host/SSH timing uncertainty. Mean-power arguments remain separate estimates." if automatic_meter else
                                      "Manual entered external-device mWh and operator-timed intervals are recorded in the meter report; mean-power arguments are separate estimates, not automatically acquired meter traces." if args.manual_meter else
                                      "Supplied means are estimates, not externally collected meter traces."}, indent=2) + "\n")
                    print(f"Collected {results / (trial + '.json')}")
                    if args.manual_meter:
                        action = meter_next_action()
                        if action == "q":
                            print("Operator requested quit; stopping the experiment queue.")
                            raise KeyboardInterrupt
                        if action == "s":
                            return
                        if action == "n":
                            break
                    repeat += 1


def completed_meter_records(results):
    """Read local, fully collected trials once; a meter trace alone is not completion."""
    records = []
    for path in sorted(results.glob("*.meter.json")):
        try:
            session = json.loads(path.read_text())
            if session.get("state") != "completed":
                continue
            trial = path.name.removesuffix(".meter.json")
            if session["metadata"]["trial"] != trial or session["metadata"]["benchmark_json"] != trial + ".json":
                continue
            required = [results / (trial + suffix) for suffix in (
                ".json", ".deployment.json", ".log", ".json.hardware.json", ".json.telemetry.jsonl")]
            if not all(p.is_file() for p in required):
                continue
            if session.get("acquisition") == "fnb58_usb" and (
                session.get("raw_trace") != trial + ".meter.jsonl" or
                not (results / (trial + ".meter.jsonl")).is_file() or
                (results / (trial + ".meter.jsonl")).stat().st_size == 0
            ):
                continue
            benchmark = json.loads(required[0].read_text())
            deployment = json.loads(required[1].read_text())
            hardware = json.loads(required[3].read_text())
            if hardware.get("exit_code") != 0:
                continue
            records.append((path, session, benchmark, deployment))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return records


def completed_meter_record(records, args, identity, model, backend, scope, threads):
    backend_names = {"keras": {"keras_fp32", "keras_modular_fp32"}, "fp32": {"tflite_fp32"},
                     "int8": {"tflite_int8"}, "qat": {"keras_modular_qat"},
                     "host-snn": {"component_cpu_legacy"}, "akida": {"component_akida"}}
    def valid_interval(value):
        return (isinstance(value, dict) and not value.get("skipped")
                and math.isfinite(value["duration_seconds"])
                and value["duration_seconds"] >= getattr(args, "meter_seconds", 300)
                and math.isfinite(value["measured_mwh"]) and value["measured_mwh"] >= 0)

    for path, session, benchmark, deployment in records:
        try:
            metadata = session["metadata"]
            if (metadata["model"], metadata["backend"], metadata["scope"], metadata["threads"]) != (model, backend, scope, threads):
                continue
            automatic = getattr(args, "fnb58_meter", False)
            if (session.get("acquisition") == "fnb58_usb") != automatic:
                continue
            if automatic and (session.get("settling_seconds") != args.meter_settling_seconds or not valid_interval(session["idle"])):
                continue
            if automatic and session.get("meter_host", "local") != getattr(args, "meter_host", "local"):
                continue
            if not valid_interval(session["inference"]) or session["inference"]["completed_invocations"] <= 0:
                continue
            # Legacy reports predate explicit host fields and used these defaults.
            if deployment.get("host", "raspberry") != args.host or deployment.get("directory", "navir_pi_v2") != args.directory:
                continue
            if deployment.get("representative_batches", 100) != getattr(args, "representative_batches", 100):
                continue
            # The trial suffix has five fields; labels themselves may contain __.
            label = metadata["trial"].rsplit("__", 5)[0]
            snapshot = (Path(args.artifacts).resolve() / "pi/bundles" / label / "recipe.yaml"
                        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label) else None)
            if (not bundle_identities_match(deployment.get("bundle", {}), identity, snapshot)
                    or deployment.get("meter_report") != path.name):
                continue
            if (benchmark.get("backend") not in backend_names[backend]
                    or benchmark.get("measurement_mode") != "operator_controlled"
                    or benchmark.get("measurement_scope") != scope or benchmark.get("num_threads") != threads
                    or benchmark.get("warmup_iterations", -1) < args.warmup
                    or benchmark.get("measured_iterations", 0) <= 0
                    or benchmark.get("input_snr_db") != identity["snr_db"]
                    or benchmark.get("input_condition") != ("clean" if identity["snr_db"] is None else "snr")):
                continue
            if backend == "qat":
                execution = benchmark.get("execution_report", {})
                if getattr(args, "quantized_execution", "graph") == "graph":
                    if execution.get("mode") != "graph_no_meta_optimizer" or execution.get("exact_logit_parity") is not True:
                        continue  # Historical eager QAT runs do not satisfy graph remeasurement.
                elif execution.get("mode", "eager") != "eager":
                    continue
            return path
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "test"))
    parser.add_argument("--queue-script", help="Generated automatic queue to execute using one meter connection")
    parser.add_argument("--host", default="raspberry")
    parser.add_argument("--directory", default="navir_pi_v2")
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    parser.add_argument("--model")
    parser.add_argument("--recipe")
    parser.add_argument("--checkpoint")
    parser.add_argument("--label")
    parser.add_argument("--backends", default="fp32 int8")
    parser.add_argument("--quantized-execution", choices=("graph", "eager"), default="graph")
    parser.add_argument("--require-quantized-graph", action="store_true")
    parser.add_argument("--prepare-backends", help="Prepare/reuse this full backend bundle, but execute only --backends")
    parser.add_argument("--scopes", default="window")
    parser.add_argument("--threads", default="1 4")
    parser.add_argument("--repeats", type=int, default=1, help="Trials for an individual model test; generated queues always use one")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--representative-batches", type=int, default=100)
    parser.add_argument("--snr-db", type=float)
    parser.add_argument("--idle-w", type=float)
    parser.add_argument("--active-w", type=float)
    parser.add_argument("--output", default=str(ROOT / "artifacts/experiment-scripts/pi-experiments.sh"))
    parser.add_argument("--target-windows-per-second", type=float, help="Pace inference at this average window rate")
    parser.add_argument("--component-only", choices=("image", "video", "spec", "head"),
                        help="Measure one component's forward call alone (host-snn or akida backend)")
    parser.add_argument("--results-dir", help="Where to collect results (default: ARTIFACTS/benchmarks/pi)")
    meter_mode = parser.add_mutually_exclusive_group()
    meter_mode.add_argument("--manual-meter", action="store_true")
    meter_mode.add_argument("--fnb58-meter", action="store_true", help="Automatically acquire the USB FNB58 on --meter-host")
    parser.add_argument("--meter-device", help="Explicit /dev/hidrawN (default: discover the single FNB58)")
    parser.add_argument("--meter-host", default="local", help="USB meter SSH host/alias, or local for this PC (default)")
    parser.add_argument("--meter-python", default="python3", help="Python interpreter on --meter-host (stdlib only)")
    parser.add_argument("--meter-settling-seconds", type=float, default=30, help="Unmeasured inference settling interval in automatic mode")
    parser.add_argument("--meter-seconds", type=float, default=300, help="Idle/inference duration in automatic mode; notification time in manual mode")
    args = parser.parse_args(argv)
    if args.require_quantized_graph and (args.quantized_execution != "graph" or args.backends.split() != ["qat"]):
        parser.error("--require-quantized-graph requires --backends qat and --quantized-execution graph")
    if not args.meter_host or args.meter_host.startswith("-") or any(c.isspace() for c in args.meter_host):
        parser.error("--meter-host must be local or one SSH host/alias")
    if not args.backends.split():
        parser.error("Choose at least one backend")
    if any(b not in {"keras", "fp32", "int8", "qat", "host-snn", "akida"} for b in args.backends.split()):
        parser.error("Unsupported backend")
    if args.prepare_backends is not None and (
        not args.prepare_backends.split()
        or any(b not in {"keras", "fp32", "int8", "qat", "host-snn", "akida"} for b in args.prepare_backends.split())
        or not set(args.backends.split()).issubset(args.prepare_backends.split())
    ):
        parser.error("--prepare-backends must contain all executed backends and only supported backend names")
    if not math.isfinite(args.meter_seconds) or args.meter_seconds <= 0:
        parser.error("Meter notification duration must be a positive finite number")
    if not math.isfinite(args.meter_settling_seconds) or args.meter_settling_seconds < 0:
        parser.error("Meter settling duration must be a nonnegative finite number")
    if args.samples <= 0 or args.repeats <= 0 or args.warmup < 0 or args.iterations <= 0 or args.seconds < 0:
        parser.error("Invalid sample/repeat/timing settings")
    if not args.threads.split() or any(int(t) <= 0 for t in args.threads.split()):
        parser.error("Threads must be positive integers")
    if not args.scopes.split() or any(s not in {"window", "sentence"} for s in args.scopes.split()):
        parser.error("Scopes must be window and/or sentence")
    return args


def main():
    args = parse_args()
    try:
        {"setup": setup, "test": test_model}[args.action](args)
    except KeyboardInterrupt:
        print("Meter/experiment session canceled by operator. Existing results and folders retained.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
