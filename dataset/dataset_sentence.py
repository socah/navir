import os
import pickle
import random
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import einops
import librosa
import numpy as np
import soundata
import tensorflow as tf
import zarr
from natsort import natsorted
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from utils.audio_augmentation import select_urbansound_ids
from utils.data_processing import audio_to_logmel, get_urbansound_sample_spectrogram
from utils.memory_cache import PartialMemoryCache, resolve_cache_limit, select_cache_keys


def create_sample_indices(
    zarr_data_path="GRID_data.zarr",
    idxs_path="sample_idxs.pkl",
    video_key="lips_mediapipe",
    use_video=True,
    **kwargs,
):
    """Index word-level sentence samples in either supported Zarr layout."""
    if kwargs.get("use_landmarks", False):
        raise ValueError("Landmark inputs are not supported.")
    if kwargs.get("label_type", "word") != "word":
        raise ValueError("Only word-level labels are supported.")

    dataset_zarr = zarr.open(zarr_data_path, mode="r")
    sample_idxs = []
    missing_video = 0
    missing_labels = 0

    def pad_words(word_seq):
        word_seq = tf.cast(tf.convert_to_tensor(word_seq), tf.int32)[:10]
        word_seq_len = int(tf.shape(word_seq)[0])
        return tf.pad(word_seq, [[0, 10 - tf.shape(word_seq)[0]]]), word_seq_len

    for top_group in tqdm(
        natsorted(list(dataset_zarr.keys())),
        position=0,
        desc="Indexing dataset",
        leave=False,
    ):
        group = dataset_zarr[top_group]
        child_keys = list(group.keys())
        if not child_keys:
            continue
        first_child = group[child_keys[0]]
        is_legacy = hasattr(first_child, "keys") and "align" in first_child

        if is_legacy:
            samples = (("", sample, group[sample]) for sample in child_keys)
        else:
            samples = (
                (sample_group, sample, group[sample_group][sample])
                for sample_group in child_keys
                for sample in group[sample_group].keys()
            )

        for sample_group, sample, sample_zarr in samples:
            if use_video and video_key not in sample_zarr:
                missing_video += 1
                continue
            if is_legacy:
                if "align" not in sample_zarr:
                    missing_labels += 1
                    continue
                word_seq_raw = [alignment[-1] for alignment in sample_zarr["align"][:]][1:-1]
            else:
                if "transcript_word_idx" not in sample_zarr:
                    missing_labels += 1
                    continue
                word_seq_raw = sample_zarr["transcript_word_idx"][:]

            words, word_seq_len = pad_words(word_seq_raw)
            sample_idxs.append(
                {
                    "speaker": top_group,
                    "sample_group": sample_group,
                    "sample": sample,
                    "words": words,
                    "word_seq_len": word_seq_len,
                }
            )

    if not sample_idxs:
        details = []
        if missing_video:
            details.append(f"{missing_video} missing video key {video_key!r}")
        if missing_labels:
            details.append(f"{missing_labels} missing transcript labels")
        suffix = f" ({', '.join(details)})" if details else ""
        raise ValueError(
            f"No samples could be indexed from {zarr_data_path}{suffix}. "
            "Run the required dataset preprocessing before creating the index."
        )

    index_dir = os.path.dirname(idxs_path)
    if index_dir:
        os.makedirs(index_dir, exist_ok=True)
    with open(idxs_path, "wb") as f:
        pickle.dump(sample_idxs, f)
    print(f"Created {len(sample_idxs)} sample indices and saved to {idxs_path}")
    return sample_idxs


class SentenceDataset:
    """Word-level, windowed image/audio sentence dataset used by the paper."""

    def __init__(
        self,
        zarr_data_path="GRID_data.zarr",
        batch_size=8,
        split="train",
        split_ratios=(0.8, 0.1, 0.1),
        split_factor="speaker",
        seed=42,
        file_index="read",
        idxs_path="sample_idxs_sentence.pkl",
        use_video=False,
        use_audio=True,
        use_landmarks=False,
        shuffle=True,
        num_parallel_calls=tf.data.AUTOTUNE,
        prefetch_buffer_size=tf.data.AUTOTUNE,
        video_window_size=16,
        video_frame_overlap=8,
        audio_window_size=64,
        pad_spectrogram=False,
        concat_modalities=True,
        video_key="lips_mediapipe",
        logmel_params=None,
        audio_snr_db=-10,
        noise_aug_ratio=1,
        horizontal_flip_prob=0.0,
        temporal_jitter_prob=None,
        urbansound_test_fold=None,
        grid_data_path=None,
        audio_key="audio_50k_spectrogram",
        noise_seed=None,
        audio_memory_cache_samples=0,
        video_memory_cache_samples=0,
        noise_memory_cache_clips=0,
        audio_memory_cache_fraction=0.0,
        video_memory_cache_fraction=0.0,
        noise_memory_cache_fraction=0.0,
        blas_threads=1,
        label_type="word",
        temporal_mode="windowed",
        audio_window_reference_size=None,
        audio_window_count_policy="video_length",
        tail_pad_video=False,
        **kwargs,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")
        if file_index not in ("write", "read"):
            raise ValueError("file_index must be 'write' or 'read'")
        if use_landmarks:
            raise ValueError("Landmark inputs are not supported.")
        if label_type != "word":
            raise ValueError("Only word-level labels are supported.")
        if temporal_mode != "windowed":
            raise ValueError("Only windowed temporal processing is supported.")
        if not (use_video or use_audio):
            raise ValueError("At least one of use_video or use_audio must be True")

        split_sum = sum(split_ratios)
        split_ratios = tuple(r / split_sum for r in split_ratios)
        if len(split_ratios) == 2 and split == "test":
            split = "val"

        self.zarr_data_path = zarr_data_path
        self.idxs_path = idxs_path
        self.batch_size = batch_size
        self.split = split
        self.use_video = use_video
        self.use_audio = use_audio
        self.shuffle = shuffle
        self.num_parallel_calls = num_parallel_calls
        self.prefetch_buffer_size = prefetch_buffer_size
        self.seed = seed
        self.video_window_size = video_window_size
        self.video_frame_overlap = video_frame_overlap
        self.audio_window_size = audio_window_size
        self.audio_window_reference_size = audio_window_reference_size
        self.audio_window_count_policy = audio_window_count_policy
        self.tail_pad_video = bool(tail_pad_video)
        if audio_window_count_policy not in ("video_length", "legacy_fixed_75"):
            raise ValueError("audio_window_count_policy must be 'video_length' or 'legacy_fixed_75'")
        if audio_window_size <= 0 or audio_window_size > 112:
            raise ValueError("audio_window_size must be between 1 and 112")
        if audio_window_reference_size is not None and (
            audio_window_reference_size < audio_window_size
            or audio_window_reference_size > 112
        ):
            raise ValueError("audio_window_reference_size must be between audio_window_size and 112")
        self.concat_modalities = concat_modalities
        self.video_key = video_key
        self.logmel_params = logmel_params or {}
        self.audio_snr_db = audio_snr_db
        self.urbansound_test_fold = urbansound_test_fold
        zarr_parent = os.path.dirname(os.path.abspath(zarr_data_path))
        self.grid_data_path = grid_data_path or os.path.join(zarr_parent, "GRID")
        self.data_root_path = kwargs.get("data_root_path", zarr_parent)
        self.pad_spectrogram = pad_spectrogram
        self.noise_aug_ratio = noise_aug_ratio
        self.audio_key = audio_key
        self.noise_seed = noise_seed
        self.audio_memory_cache_samples = self._validate_cache_size(
            "audio_memory_cache_samples", audio_memory_cache_samples
        )
        self.video_memory_cache_samples = self._validate_cache_size(
            "video_memory_cache_samples", video_memory_cache_samples
        )
        self.noise_memory_cache_clips = self._validate_cache_size(
            "noise_memory_cache_clips", noise_memory_cache_clips
        )
        self.audio_memory_cache_fraction = self._validate_cache_fraction(
            "audio_memory_cache_fraction", audio_memory_cache_fraction
        )
        self.video_memory_cache_fraction = self._validate_cache_fraction(
            "video_memory_cache_fraction", video_memory_cache_fraction
        )
        self.noise_memory_cache_fraction = self._validate_cache_fraction(
            "noise_memory_cache_fraction", noise_memory_cache_fraction
        )
        self.blas_threads = self._validate_positive_int("blas_threads", blas_threads)
        self._blas_thread_controller = threadpool_limits(
            limits=self.blas_threads,
            user_api="blas",
        )
        self.max_label_length = 10
        self.horizontal_flip_prob = self._validate_probability(
            "horizontal_flip_prob", horizontal_flip_prob
        )
        self.temporal_jitter_prob = self._validate_probability(
            "temporal_jitter_prob", temporal_jitter_prob or 0.0
        )
        self.apply_visual_augmentation = split == "train"
        self.audio_sample_rate = self.logmel_params.get("sr", 50000)
        if "sr" not in self.logmel_params:
            print("Warning: 'sr' not found in logmel_params, using default value of 50000")
        if self.audio_key is None:
            print("Audio key is None, will compute log-mel spectrograms on the fly from raw audio.")
        if self.use_audio:
            print(f"BLAS threads per preprocessing call: {self.blas_threads}")

        if use_video:
            frame_sizes = {"lips_mediapipe": (32, 64)}
            if video_key not in frame_sizes:
                raise ValueError(f"Unsupported video_key: {video_key}")
            self.frame_size = frame_sizes[video_key]
        else:
            self.frame_size = (0, 0)

        self.dataset_zarr = zarr.open(zarr_data_path, mode="r")
        self.vocab_size = self.dataset_zarr.attrs.get("vocab_size", None)
        self.zarr_layout = self._detect_zarr_layout()
        print(f"Detected zarr layout: {self.zarr_layout}")

        if file_index == "write":
            sample_idxs = create_sample_indices(
                zarr_data_path=zarr_data_path,
                idxs_path=idxs_path,
                video_key=video_key,
                use_video=use_video or audio_window_count_policy == "video_length",
            )
        else:
            with open(idxs_path, "rb") as f:
                sample_idxs = pickle.load(f)

        self.sample_idxs = self._split_samples(
            sample_idxs, split_factor, split_ratios, seed, kwargs
        )
        sample_cache_modality = self._sample_cache_modality(use_video, use_audio)
        audio_keys = (
            [self._sample_cache_key(sample) for sample in self.sample_idxs]
            if sample_cache_modality == "audio"
            else []
        )
        self.audio_cache_total = len(set(audio_keys))
        audio_cache_limit = resolve_cache_limit(
            self.audio_cache_total,
            self.audio_memory_cache_samples,
            self.audio_memory_cache_fraction,
        )
        self.audio_memory_cache = PartialMemoryCache(select_cache_keys(audio_keys, audio_cache_limit))
        video_keys = (
            [self._sample_cache_key(sample) for sample in self.sample_idxs]
            if sample_cache_modality == "video"
            else []
        )
        self.video_cache_total = len(set(video_keys))
        video_cache_limit = resolve_cache_limit(
            self.video_cache_total,
            self.video_memory_cache_samples,
            self.video_memory_cache_fraction,
        )
        self.video_memory_cache = PartialMemoryCache(select_cache_keys(video_keys, video_cache_limit))
        self.dataset_length = len(self.sample_idxs)
        if use_video:
            self.frame_size = self._infer_frame_size(self.frame_size)

        frame_step = video_window_size - video_frame_overlap
        if frame_step <= 0:
            raise ValueError("video_frame_overlap must be smaller than video_window_size")
        from utils.temporal_windowing import window_geometry
        # Compatibility/reference value only; actual recordings supply their
        # own lengths. CTC also derives time dimensions dynamically.
        self.num_windows = window_geometry(75, video_window_size, frame_step, self.tail_pad_video)[0]
        print(
            f"Number of samples in {split} set: {self.dataset_length}, "
            f"75-frame reference window count: {self.num_windows}; "
            f"audio window-count policy: {self.audio_window_count_policy}"
        )

        if self.use_audio and urbansound_test_fold is not None:
            self.noise_dataset = soundata.initialize("urbansound8k")
            self.noise_clip_ids = select_urbansound_ids(
                self.noise_dataset,
                test_fold=urbansound_test_fold,
                split=split,
                seed=seed,
            )
            noise_ids = [clip_id for pair in self.noise_clip_ids for clip_id in pair]
            self.noise_cache_total = len(set(noise_ids))
            noise_cache_limit = resolve_cache_limit(
                self.noise_cache_total,
                self.noise_memory_cache_clips,
                self.noise_memory_cache_fraction,
            )
            self.noise_memory_cache = PartialMemoryCache(
                select_cache_keys(noise_ids, noise_cache_limit)
            )
        else:
            self.noise_cache_total = 0
            self.noise_memory_cache = PartialMemoryCache()

        if (
            self.audio_memory_cache.keys
            or self.video_memory_cache.keys
            or self.noise_memory_cache.keys
        ):
            print(
                f"Partial memory cache for {split}: "
                f"clean audio {self._cache_selection(self.audio_memory_cache, self.audio_cache_total)}, "
                f"cropped video {self._cache_selection(self.video_memory_cache, self.video_cache_total)}, "
                f"noise clips {self._cache_selection(self.noise_memory_cache, self.noise_cache_total)}"
            )
            self._warm_memory_cache()

    @staticmethod
    def _sample_cache_modality(use_video, use_audio):
        if use_audio:
            return "audio"
        if use_video:
            return "video"
        return None

    @staticmethod
    def _validate_probability(name, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
        return value

    @staticmethod
    def _validate_cache_size(name, value):
        value = int(value)
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
        return value

    @staticmethod
    def _validate_positive_int(name, value):
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {value}")
        return value

    @staticmethod
    def _validate_cache_fraction(name, value):
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
        return value

    @staticmethod
    def _cache_selection(cache, total):
        selected = len(cache.keys)
        percentage = 100.0 * selected / total if total else 0.0
        return f"{selected}/{total} ({percentage:.1f}%)"

    def memory_cache_summary(self):
        entries = []
        for label, cache, total in (
            ("clean audio", self.audio_memory_cache, self.audio_cache_total),
            ("cropped video", self.video_memory_cache, self.video_cache_total),
            ("noise clips", self.noise_memory_cache, self.noise_cache_total),
        ):
            selected = len(cache.keys)
            if selected:
                entries.append(
                    f"{label} {len(cache)}/{selected} populated from {total} total, "
                    f"{cache.bytes / (1024 ** 2):.1f} MiB, {cache.hits} hits"
                )
        return "; ".join(entries)

    def _cache_warmup_workers(self):
        try:
            workers = int(self.num_parallel_calls)
        except (TypeError, ValueError):
            workers = -1
        if workers <= 0:
            workers = min(32, os.cpu_count() or 1)
        return max(1, workers)

    def _warm_memory_cache(self):
        selected_audio = [
            sample
            for sample in self.sample_idxs
            if self._sample_cache_key(sample) in self.audio_memory_cache.keys
        ]
        selected_video = [
            sample
            for sample in self.sample_idxs
            if self._sample_cache_key(sample) in self.video_memory_cache.keys
        ]
        selected_noise = sorted(self.noise_memory_cache.keys, key=repr)
        total = len(selected_audio) + len(selected_video) + len(selected_noise)
        workers = self._cache_warmup_workers()
        start = time.perf_counter()
        print(f"Warming {self.split} memory cache: {total} items using {workers} workers")

        def warm_audio(metadata):
            speaker, sample_group, sample_id = self._sample_cache_key(metadata)
            sample = self._resolve_sample_group(speaker, sample_group, sample_id)
            self._load_audio(sample, speaker, sample_group, sample_id)

        def warm_video(metadata):
            speaker, sample_group, sample_id = self._sample_cache_key(metadata)
            sample = self._resolve_sample_group(speaker, sample_group, sample_id)
            self._load_video(sample, speaker, sample_group, sample_id)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            for _ in tqdm(
                executor.map(warm_audio, selected_audio),
                total=len(selected_audio),
                desc=f"Caching {self.split} audio",
                leave=False,
            ):
                pass
            for _ in tqdm(
                executor.map(warm_video, selected_video),
                total=len(selected_video),
                desc=f"Caching {self.split} video",
                leave=False,
            ):
                pass
            for _ in tqdm(
                executor.map(self._load_noise_audio, selected_noise),
                total=len(selected_noise),
                desc=f"Caching {self.split} noise",
                leave=False,
            ):
                pass

        elapsed = time.perf_counter() - start
        rate = total / elapsed if elapsed else float("inf")
        print(
            f"Memory cache ready for {self.split} in {elapsed:.1f}s "
            f"({rate:.1f} items/s): {self.memory_cache_summary()}"
        )

    @staticmethod
    def _sample_cache_key(sample):
        return (
            sample["speaker"],
            sample.get("sample_group", ""),
            sample["sample"],
        )

    def _detect_zarr_layout(self):
        layouts = set()
        for top_key in self.dataset_zarr.keys():
            children = list(self.dataset_zarr[top_key].keys())
            if not children:
                continue
            first_child = self.dataset_zarr[top_key][children[0]]
            layout = "legacy" if hasattr(first_child, "keys") and "align" in first_child else "hierarchical"
            layouts.add(layout)
        if len(layouts) > 1:
            return "mixed"
        return next(iter(layouts), "legacy")

    def _resolve_sample_group(self, speaker, sample_group, sample_id):
        if sample_group in ("", None):
            return self.dataset_zarr[speaker][sample_id]
        return self.dataset_zarr[speaker][sample_group][sample_id]

    def _infer_frame_size(self, default):
        for metadata in self.sample_idxs:
            sample = self._resolve_sample_group(
                metadata["speaker"], metadata.get("sample_group", ""), metadata["sample"]
            )
            if self.video_key in sample and len(sample[self.video_key].shape) >= 3:
                return tuple(int(v) for v in sample[self.video_key].shape[1:3])
        return default

    @staticmethod
    def _sentence_key(sample):
        words = sample["words"]
        words = words.numpy() if isinstance(words, tf.Tensor) else np.asarray(words)
        return tuple(int(v) for v in words[: int(sample["word_seq_len"])])

    def _split_samples(self, samples, split_factor, ratios, seed, options):
        if split_factor == "speaker":
            speakers = sorted({sample["speaker"] for sample in samples})
            # Resolve numbered folds only inside the data loader. Never write the
            # private recording-set identifiers into recipes or experiment logs.
            speaker_numbers = {speaker: i + 1 for i, speaker in enumerate(speakers)}
            fold = options.get("speaker_fold")
            if fold is not None:
                expected = options.get("expected_num_speakers")
                if expected is not None and len(speakers) != expected:
                    raise ValueError(
                        f"Expected {expected} speakers for cross-validation, found {len(speakers)}."
                    )
                if isinstance(fold, bool) or not isinstance(fold, int) or not 1 <= fold <= len(speakers):
                    raise ValueError(f"speaker_fold must be an integer between 1 and {len(speakers)}")
                if options.get("val_speakers") or options.get("test_speakers") or options.get("exclude_speakers"):
                    raise ValueError("speaker_fold cannot be combined with explicit speaker lists")
                held_out = speakers[fold - 1]
                selected = (
                    [speaker for speaker in speakers if speaker != held_out]
                    if self.split == "train" else [held_out]
                )
                print(f"Speaker fold {fold}: {len(selected)} speakers selected for {self.split}")
                return [sample for sample in samples if sample["speaker"] in selected]
            random.Random(seed).shuffle(speakers)
            print(f"Total speakers in dataset: {len(speakers)}")
            if options.get("split_setting", []) == -1:
                val = options.get("val_speakers", [])
                test = options.get("test_speakers", [])
                excluded = options.get("exclude_speakers", [])
                if self.split == "train":
                    selected = [s for s in speakers if s not in val + test + excluded]
                elif self.split == "val":
                    selected = val
                else:
                    selected = test
            else:
                selected = self._ratio_slice(speakers, ratios)
            print(f"Selected speaker numbers for {self.split}: {[speaker_numbers.get(s, 'unavailable') for s in selected]}")
            return [sample for sample in samples if sample["speaker"] in selected]

        if split_factor == "sentence":
            sentence_keys = sorted({self._sentence_key(sample) for sample in samples})
            random.Random(seed).shuffle(sentence_keys)
            print(f"Total unique sentences in dataset: {len(sentence_keys)}")
            if options.get("split_setting", []) == -1:
                def keys_for(name):
                    return [
                        sentence_keys[i]
                        for i in options.get(name, [])
                        if 0 <= i < len(sentence_keys)
                    ]
                val = keys_for("val_sentence_ids")
                test = keys_for("test_sentence_ids")
                excluded = keys_for("exclude_sentence_ids")
                if self.split == "train":
                    selected = [k for k in sentence_keys if k not in val + test + excluded]
                elif self.split == "val":
                    selected = val
                else:
                    selected = test
            else:
                selected = self._ratio_slice(sentence_keys, ratios)
            selected = set(selected)
            print(f"Selected unique sentences for {self.split}: {len(selected)}")
            return [sample for sample in samples if self._sentence_key(sample) in selected]

        if split_factor == "speaker_fixed_eval":
            count = int(options.get("eval_samples_per_speaker", 255))
            if count <= 0:
                raise ValueError("eval_samples_per_speaker must be > 0")
            by_speaker = defaultdict(list)
            for sample in samples:
                by_speaker[sample["speaker"]].append(sample)
            selected = []
            for speaker in sorted(by_speaker):
                speaker_samples = by_speaker[speaker]
                if len(speaker_samples) < count:
                    raise ValueError(
                        f"A speaker has only {len(speaker_samples)} samples, "
                        f"but eval_samples_per_speaker={count}."
                    )
                random.Random(f"{seed}:{speaker}").shuffle(speaker_samples)
                selected.extend(speaker_samples[count:] if self.split == "train" else speaker_samples[:count])
            return selected

        raise NotImplementedError(f"Unsupported split_factor: {split_factor}")

    def _ratio_slice(self, items, ratios):
        n_train = max(int(ratios[0] * len(items)), 1)
        n_val = max(int(ratios[1] * len(items)), 1)
        if self.split == "train":
            return items[:n_train]
        if self.split == "val":
            return items[n_train:n_train + n_val]
        return items[n_train + n_val:]

    def _read_clean_audio(self, sample, speaker, sample_group, sample_id):
        if self.zarr_layout == "legacy":
            wav_path = os.path.join(self.grid_data_path, speaker, "audio_50k", f"{sample_id}.wav")
        else:
            source_wav = sample.attrs.get("source.wav", "")
            wav_path = source_wav if os.path.isabs(source_wav) else os.path.join(self.data_root_path, source_wav)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            audio, _ = librosa.load(wav_path, sr=self.audio_sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32)

    def _load_clean_audio(self, sample, speaker, sample_group, sample_id):
        key = (speaker, sample_group, sample_id)
        return self.audio_memory_cache.get_or_load(
            key,
            lambda: self._read_clean_audio(sample, speaker, sample_group, sample_id),
        )

    def _load_noise_audio(self, clip_id):
        def load():
            audio, sample_rate = self.noise_dataset.clip(clip_id).audio
            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=self.audio_sample_rate,
                res_type="soxr_mq",
            )
            return np.asarray(audio, dtype=np.float32)

        return self.noise_memory_cache.get_or_load(clip_id, load)

    def _load_precomputed_audio(self, sample, speaker, sample_group, sample_id):
        key = (speaker, sample_group, sample_id)
        return self.audio_memory_cache.get_or_load(
            key,
            lambda: np.asarray(sample[self.audio_key][:], dtype=np.float32),
        )

    def _load_video(self, sample, speaker, sample_group, sample_id):
        key = (speaker, sample_group, sample_id)
        return self.video_memory_cache.get_or_load(
            key,
            lambda: np.asarray(sample[self.video_key][:], dtype=np.uint8),
        )

    def _load_audio(self, sample, speaker, sample_group, sample_id):
        noise_seed = None if self.noise_seed is None else f"{self.noise_seed}:{speaker}:{sample_id}"
        if self.urbansound_test_fold is not None:
            grid_audio = self._load_clean_audio(sample, speaker, sample_group, sample_id)
            return get_urbansound_sample_spectrogram(
                self.grid_data_path,
                self.noise_dataset,
                self.noise_clip_ids,
                speaker,
                sample_id,
                self.logmel_params,
                desired_snr_db=self.audio_snr_db,
                add_noise_prob=self.noise_aug_ratio,
                audio_sample_rate=self.audio_sample_rate,
                random_seed=noise_seed,
                grid_audio=grid_audio,
                noise_audio_loader=self._load_noise_audio,
            )
        if self.audio_key is not None:
            return self._load_precomputed_audio(sample, speaker, sample_group, sample_id)
        key = (speaker, sample_group, sample_id)
        return self.audio_memory_cache.get_or_load(
            key,
            lambda: audio_to_logmel(
                self._read_clean_audio(sample, speaker, sample_group, sample_id),
                **self.logmel_params,
            ).T,
        )

    def _extract_audio_windows(self, audio, num_windows):
        """Use shared centers for context ablations and silence-pad short clips.

        No reference size preserves historical width-dependent centers. A shared
        reference of 72 makes widths 48/60/72 nested around identical centers.
        Audio is already scaled; zero represents -80 dB silence.
        """
        reference = self.audio_window_reference_size or self.audio_window_size
        right_margin = (
            reference - reference // 2
            if self.audio_window_reference_size is not None else reference // 2
        )
        missing = tf.maximum(reference - tf.shape(audio)[0], 0)
        audio = tf.pad(audio, [[missing // 2, missing - missing // 2], [0, 0]])
        audio_len = tf.shape(audio)[0]
        centers = tf.cast(
            tf.linspace(
                tf.cast(reference // 2, tf.float32),
                tf.cast(audio_len - right_margin, tf.float32),
                num_windows,
            ),
            tf.int32,
        )
        starts = tf.clip_by_value(
            centers - self.audio_window_size // 2, 0, audio_len - self.audio_window_size
        )
        indices = starts[:, None] + tf.range(self.audio_window_size)[None, :]
        return tf.gather(audio, indices)

    def create_tf_dataset(self, include_ctc_metadata=False):
        from utils.temporal_windowing import frame_video, tf_window_geometry
        sample_data = {
            "speaker": [s["speaker"] for s in self.sample_idxs],
            "sample_group": [s.get("sample_group", "") for s in self.sample_idxs],
            "sample": [s["sample"] for s in self.sample_idxs],
            "words": [s["words"] for s in self.sample_idxs],
            "word_seq_len": [s["word_seq_len"] for s in self.sample_idxs],
            "record_index": list(range(len(self.sample_idxs))),
        }
        dataset = tf.data.Dataset.from_tensor_slices(sample_data)
        if self.shuffle:
            dataset = dataset.shuffle(len(self.sample_idxs), seed=self.seed, reshuffle_each_iteration=True)

        def load_from_zarr(args):
            def load_numpy(speaker, sample_group, sample_id):
                speaker = speaker.numpy().decode("utf-8")
                sample_group = sample_group.numpy().decode("utf-8")
                sample_id = sample_id.numpy().decode("utf-8")
                sample = self._resolve_sample_group(speaker, sample_group, sample_id)
                audio = self._load_audio(sample, speaker, sample_group, sample_id) if self.use_audio else np.zeros((0,), np.float32)
                video = (
                    self._load_video(sample, speaker, sample_group, sample_id)
                    if self.use_video
                    else np.zeros((0,), np.uint8)
                )
                # Audio-only needs crop metadata, not the video pixels. Never
                # substitute a fixed GRID-length sequence for variable NAVIR clips.
                video_length = (
                    sample[self.video_key].shape[0]
                    if self.use_video or self.audio_window_count_policy == "video_length"
                    else 75
                )
                return audio, video, np.int32(video_length)

            audio, video, video_length = tf.py_function(
                load_numpy,
                [args["speaker"], args["sample_group"], args["sample"]],
                [tf.float32, tf.uint8, tf.int32],
            )
            if self.use_audio:
                audio.set_shape([None, 112])
            if self.use_video:
                video.set_shape([None, *self.frame_size, 3])
            video_length.set_shape([])
            return audio, video, video_length, args["words"], args["word_seq_len"], args["record_index"]

        dataset = dataset.map(load_from_zarr, num_parallel_calls=self.num_parallel_calls)

        def process_sample(audio, video, video_length, labels, label_len, record_index):
            stride = self.video_window_size - self.video_frame_overlap
            baseline_steps, _ = tf_window_geometry(video_length, self.video_window_size, stride, self.tail_pad_video)
            if self.use_audio:
                audio = tf.clip_by_value((audio + 80.0) * (255.0 / 80.0), 0.0, 255.0)

            if self.use_video:
                if self.apply_visual_augmentation and self.temporal_jitter_prob > 0.0:
                    count = tf.shape(video)[0]
                    jitter = tf.random.uniform([count]) < self.temporal_jitter_prob
                    repeats = tf.where(
                        jitter,
                        tf.where(tf.random.uniform([count]) < 0.5, 0, 2),
                        1,
                    )
                    indices = tf.repeat(tf.range(count), repeats)
                    indices = tf.cond(tf.size(indices) > 0, lambda: indices, lambda: tf.zeros([1], tf.int32))
                    video = tf.gather(video, indices)
                video = tf.cast(tf.squeeze(tf.image.rgb_to_grayscale(video), -1), tf.float32)
                if self.apply_visual_augmentation and self.horizontal_flip_prob > 0.0:
                    video = tf.cond(
                        tf.random.uniform(()) < self.horizontal_flip_prob,
                        lambda: tf.reverse(video, axis=[2]),
                        lambda: video,
                    )
                frames = frame_video(
                    video,
                    self.video_window_size,
                    stride,
                    self.tail_pad_video,
                )
                frames = einops.rearrange(frames, "t n h w -> t h w n")
                num_windows = tf.shape(frames)[0]
            else:
                frames = tf.zeros([0], tf.float32)
                num_windows = baseline_steps

            tf.debugging.assert_positive(num_windows, message="Recording has no complete video windows")

            if self.use_audio:
                spec = self._extract_audio_windows(audio, num_windows)
                pad_top = (112 - tf.shape(spec)[1]) // 2
                spec = tf.pad(spec, [[0, 0], [pad_top, 112 - tf.shape(spec)[1] - pad_top], [0, 0]])
                spec = spec[..., None]
            else:
                spec = tf.zeros([0], tf.float32)

            if self.concat_modalities:
                features = tf.concat([frames, spec], axis=-1) if self.use_video else spec
                return features, labels, label_len, num_windows, record_index, baseline_steps
            return frames, spec, labels, label_len, num_windows, record_index, baseline_steps

        dataset = dataset.map(process_sample, num_parallel_calls=self.num_parallel_calls)

        if self.concat_modalities:
            channels = self.video_window_size + 1 if self.use_video and self.use_audio else self.video_window_size if self.use_video else 1
            shape = [None, *self.frame_size, channels] if self.use_video else [None, 112, 112, 1]
            dataset = dataset.map(
                lambda x, y, w, t, i, b: (
                    tf.ensure_shape(x, shape),
                    tf.ensure_shape(y, [10]),
                    tf.ensure_shape(w, []),
                    tf.ensure_shape(t, []),
                    tf.cast(i, tf.int32), tf.cast(b, tf.int32),
                )
            )
            dataset = dataset.padded_batch(
                self.batch_size,
                padded_shapes=(shape, [10], [], [], [], []),
                padding_values=(0.0, *[tf.constant(0, tf.int32)] * 5),
            )

            def flatten_time_axis(x, y, label_len, logit_len, record_index, baseline_steps):
                x = einops.rearrange(x, "b t h w c -> (b t) h w c")
                labels = tf.concat([y, label_len[:, None], logit_len[:, None]], axis=-1)
                if include_ctc_metadata:
                    return x, labels, {"record_index": record_index, "baseline_steps": baseline_steps}
                return x, labels

            dataset = dataset.map(flatten_time_axis, num_parallel_calls=self.num_parallel_calls)
        else:
            frame_shape = [None, *self.frame_size, self.video_window_size] if self.use_video else [0]
            spec_shape = [None, 112, 112, 1] if self.use_audio else [0]
            dataset = dataset.map(
                lambda frames, spec, y, w, t, i, b: (
                    tf.ensure_shape(frames, frame_shape),
                    tf.ensure_shape(spec, spec_shape),
                    tf.ensure_shape(y, [10]),
                    tf.ensure_shape(w, []),
                    tf.ensure_shape(t, []),
                    tf.cast(i, tf.int32), tf.cast(b, tf.int32),
                )
            )
            dataset = dataset.padded_batch(
                self.batch_size,
                padded_shapes=(frame_shape, spec_shape, [10], [], [], [], []),
                padding_values=(0.0, 0.0, *[tf.constant(0, tf.int32)] * 5),
            )

            def group_data(frames, spec, words, label_len, logit_len, record_index, baseline_steps):
                labels = tf.concat([words, label_len[:, None], logit_len[:, None]], axis=-1)
                if include_ctc_metadata:
                    return (frames, spec), labels, {"record_index": record_index, "baseline_steps": baseline_steps}
                return (frames, spec), labels

            dataset = dataset.map(group_data, num_parallel_calls=self.num_parallel_calls)

        return dataset.prefetch(self.prefetch_buffer_size)

    def __len__(self):
        return (self.dataset_length + self.batch_size - 1) // self.batch_size


def create_sentence_tf_dataset(*args, **kwargs):
    return SentenceDataset(*args, **kwargs).create_tf_dataset()
