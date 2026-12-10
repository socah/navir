import argparse
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_COMMANDS_FILE = SCRIPT_DIR / "dataset_spoken_commands.txt"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "recordings"
V4L_BY_ID_DIR = Path("/dev/v4l/by-id")


def sanitize(name: str) -> str:
    value = name.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "category"


def command_base_name(number, sentence):
    words = re.findall(r"[A-Za-z0-9]+", sentence)
    abbreviation = "".join(word[0].lower() for word in words if word) or "cmd"
    return f"{number:03d}_{abbreviation}"


def fps_is_acceptable(actual_fps, requested_fps, tolerance):
    """Match the recorder's historical behavior of accepting unknown (zero) FPS."""
    return actual_fps <= 0 or abs(actual_fps - requested_fps) <= tolerance


def trim_start(frames, audio_data, trim_seconds, fps, sample_rate):
    """Return recording data with the button-press lead-in removed."""
    trim_frames = int(round(trim_seconds * fps))
    start_frame = min(trim_frames, len(frames))
    trimmed_frames = frames[start_frame:]

    if audio_data is None:
        return trimmed_frames, None
    trim_samples = int(round(trim_seconds * sample_rate))
    start_sample = min(trim_samples, audio_data.shape[0])
    return trimmed_frames, audio_data[start_sample:]


def find_obsbot_video_id(by_id_dir=V4L_BY_ID_DIR):
    """Find the OBSBOT's primary V4L2 capture-device index."""
    try:
        candidates = sorted(
            path
            for path in Path(by_id_dir).iterdir()
            if "obsbot" in path.name.lower()
            and path.name.lower().endswith("-video-index0")
        )
    except OSError as error:
        raise RuntimeError(f"Could not inspect {by_id_dir}: {error}") from error

    if not candidates:
        raise RuntimeError(
            f"No OBSBOT video device found in {by_id_dir}. "
            "Connect the camera or pass --camera-id explicitly."
        )

    device_path = candidates[0].resolve()
    match = re.fullmatch(r"video(\d+)", device_path.name)
    if match is None:
        raise RuntimeError(f"Unexpected OBSBOT video device path: {device_path}")
    return int(match.group(1))


def find_obsbot_audio_id(sounddevice, sample_rate, channels):
    """Find an OBSBOT PortAudio input supporting the requested format."""
    matching_devices = []
    for device_id, device in enumerate(sounddevice.query_devices()):
        if "obsbot" not in device["name"].lower():
            continue
        matching_devices.append((device_id, device))
        if device["max_input_channels"] < channels:
            continue
        try:
            sounddevice.check_input_settings(
                device=device_id,
                channels=channels,
                dtype="int16",
                samplerate=sample_rate,
            )
        except Exception:
            continue
        return device_id

    if matching_devices:
        names = ", ".join(
            f"{device_id}: {device['name']}" for device_id, device in matching_devices
        )
        raise RuntimeError(
            f"OBSBOT audio device(s) found ({names}), but none support "
            f"{channels} channel(s) at {sample_rate} Hz."
        )
    raise RuntimeError(
        "No OBSBOT audio input found. Connect the camera or pass "
        "--audio-device-id explicitly."
    )


def record_audio_thread(out_list, stop_flag, sample_rate, channels, audio_device_id):
    try:
        import sounddevice as sd

        with sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
            device=audio_device_id,
        ) as stream:
            while not stop_flag.is_set():
                data, _ = stream.read(1024)
                out_list.append(data.copy())
    except Exception as error:
        print(f"Audio record error: {error}")


def terminal_input_worker(control_queue):
    try:
        import select
        import termios
        import tty

        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return
        old_settings = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        try:
            while True:
                readable, _, _ = select.select([sys.stdin], [], [], 0.1)
                if readable:
                    control_queue.put(sys.stdin.read(1))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except Exception:
        return


def build_parser():
    parser = argparse.ArgumentParser(
        description="Interactively record the NAVIR audiovisual command dataset."
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=None,
        help="V4L2 camera index (default: auto-detect OBSBOT)",
    )
    parser.add_argument(
        "--audio-device-id",
        type=int,
        default=None,
        help="PortAudio input index (default: auto-detect OBSBOT)",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--commands-file", default=str(DEFAULT_COMMANDS_FILE))
    parser.add_argument("--sample-rate", type=int, default=32000)
    parser.add_argument("--channels", type=int, default=2)
    parser.add_argument(
        "--width", "--requested-width", dest="width", type=int, default=1920
    )
    parser.add_argument(
        "--height", "--requested-height", dest="height", type=int, default=1080
    )
    parser.add_argument("--fps", "--requested-fps", dest="fps", type=float, default=30.0)
    parser.add_argument("--trim-seconds", type=float, default=0.2)
    parser.add_argument("--fps-tolerance", type=float, default=3.0)
    return parser


def record_dataset(args):
    import cv2
    import numpy as np
    import scipy.io.wavfile as wav
    import sounddevice as sd

    try:
        from .commands_parser import parse_commands_file
    except ImportError:
        from commands_parser import parse_commands_file

    commands_file = Path(args.commands_file).expanduser()
    if not commands_file.exists():
        print(f"Commands file not found: {commands_file}")
        return

    categories = parse_commands_file(str(commands_file))
    if not categories:
        print("No commands found in file")
        return

    try:
        camera_id = (
            args.camera_id if args.camera_id is not None else find_obsbot_video_id()
        )
        audio_device_id = (
            args.audio_device_id
            if args.audio_device_id is not None
            else find_obsbot_audio_id(sd, args.sample_rate, args.channels)
        )
    except RuntimeError as error:
        print(f"Device detection error: {error}")
        return

    print(f"Using video device {camera_id} and audio device {audio_device_id}")
    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        print("Failed to open camera.")
        return

    base_out = Path(args.output_dir).expanduser()
    base_out.mkdir(parents=True, exist_ok=True)

    try:
        for category_header, items in categories.items():
            category_dir = base_out / sanitize(category_header)
            category_dir.mkdir(parents=True, exist_ok=True)
            print(f"Category: {category_header} -> {category_dir}")

            for number, sentence in items:
                base_name = command_base_name(number, sentence)
                metadata_path = category_dir / f"{base_name}.json"
                if metadata_path.exists():
                    print(f"Command {number} already recorded, skipping.")
                    continue

                print("\n")
                print(f"Command {number}: {sentence}")
                print(
                    "Press 'r' in the preview window to start recording, 'q' to quit, "
                    "or 's' to skip this command."
                )

                frames = []
                audio_frames = []
                stop_audio = threading.Event()
                recording = False
                audio_thread = None
                start_time = None
                control_queue = queue.Queue()
                threading.Thread(
                    target=terminal_input_worker, args=(control_queue,), daemon=True
                ).start()

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        print("Camera frame not available")
                        break
                    frame = cv2.flip(frame, 1)

                    display = frame.copy()
                    sentence_width = cv2.getTextSize(
                        sentence, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                    )[0][0]
                    cv2.putText(
                        display,
                        sentence,
                        ((display.shape[1] - sentence_width) // 2, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                    )
                    if recording:
                        rec_width = cv2.getTextSize(
                            "REC", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
                        )[0][0]
                        cv2.putText(
                            display,
                            "REC",
                            ((display.shape[1] - rec_width) // 2, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            2,
                        )
                    cv2.imshow("Recorder", display)

                    key = cv2.waitKey(1) & 0xFF
                    try:
                        terminal_key = control_queue.get_nowait()
                    except queue.Empty:
                        terminal_key = None

                    if key == ord("q") or terminal_key in ("q", "\x1b"):
                        print("Quitting")
                        return
                    if key == ord("s") or terminal_key in ("s", "S"):
                        print("Skipping command")
                        break
                    if key == ord("r") or terminal_key in ("r", "R"):
                        if not recording:
                            print("Start recording...")
                            frames.clear()
                            audio_frames.clear()
                            stop_audio = threading.Event()
                            audio_thread = threading.Thread(
                                target=record_audio_thread,
                                args=(
                                    audio_frames,
                                    stop_audio,
                                    args.sample_rate,
                                    args.channels,
                                    audio_device_id,
                                ),
                                daemon=True,
                            )
                            audio_thread.start()
                            recording = True
                            start_time = time.time()
                        else:
                            print("Stop recording")
                            recording = False
                            duration = time.time() - (start_time or time.time())
                            stop_audio.set()
                            if audio_thread is not None:
                                audio_thread.join(timeout=2.0)

                            actual_fps = (
                                len(frames) / duration
                                if duration > 0 and frames
                                else 0.0
                            )
                            if not fps_is_acceptable(
                                actual_fps, args.fps, args.fps_tolerance
                            ):
                                print(
                                    f"\nWarning: Recorded FPS {actual_fps:.2f} is not close "
                                    f"to {args.fps:g} (tolerance +/-{args.fps_tolerance:g} fps)."
                                )
                                print("Discarding recording. Please record again.\n")
                                frames.clear()
                                audio_frames.clear()
                                continue

                            audio_data = None
                            if audio_frames:
                                try:
                                    audio_data = np.concatenate(audio_frames, axis=0)
                                except Exception as error:
                                    print(f"Failed to concat/trim audio: {error}")

                            fps_for_trim = actual_fps if actual_fps > 0 else args.fps
                            trimmed_frames, audio_trimmed = trim_start(
                                frames,
                                audio_data,
                                args.trim_seconds,
                                fps_for_trim,
                                args.sample_rate,
                            )

                            if trimmed_frames:
                                try:
                                    height, width = trimmed_frames[0].shape[:2]
                                    output_video = category_dir / f"{base_name}.avi"
                                    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
                                    video_writer = cv2.VideoWriter(
                                        str(output_video),
                                        fourcc,
                                        args.fps,
                                        (width, height),
                                    )
                                    for saved_frame in trimmed_frames:
                                        if len(saved_frame.shape) == 2:
                                            saved_frame = cv2.cvtColor(
                                                saved_frame, cv2.COLOR_GRAY2BGR
                                            )
                                        video_writer.write(saved_frame)
                                    video_writer.release()
                                    print(
                                        f"Saved video: {output_video} "
                                        f"(frames={len(trimmed_frames)})"
                                    )
                                except Exception as error:
                                    print(f"Failed to save video: {error}")

                            if audio_trimmed is not None and audio_trimmed.size:
                                try:
                                    print(
                                        audio_trimmed.shape,
                                        audio_trimmed.dtype,
                                        np.min(audio_trimmed),
                                        np.max(audio_trimmed),
                                    )
                                    output_wav = category_dir / f"{base_name}.wav"
                                    wav.write(
                                        str(output_wav), args.sample_rate, audio_trimmed
                                    )
                                    print(
                                        f"Saved audio: {output_wav} "
                                        f"(samples={audio_trimmed.shape[0]})"
                                    )
                                except Exception as error:
                                    print(f"Failed to save audio: {error}")

                            try:
                                output_text = category_dir / f"{base_name}.txt"
                                output_text.write_text(sentence + "\n", encoding="utf-8")
                                print(f"Saved sentence text: {output_text}")
                            except Exception as error:
                                print(f"Failed to save sentence text: {error}")

                            try:
                                metadata = {
                                    "command_num": number,
                                    "sentence": sentence,
                                    "frames": len(frames),
                                    "duration": float(duration),
                                    "actual_fps": float(actual_fps),
                                    "saved_fps": float(args.fps),
                                }
                                metadata_path.write_text(
                                    json.dumps(metadata, indent=2), encoding="utf-8"
                                )
                                print(f"Wrote metadata: {metadata_path}")
                            except Exception as error:
                                print(f"Failed to write metadata: {error}")
                            break

                    if recording:
                        frames.append(frame.copy())
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main(argv=None):
    args = build_parser().parse_args(argv)
    record_dataset(args)


if __name__ == "__main__":
    main()
