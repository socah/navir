import random

import librosa
import numpy as np


DEFAULT_URBANSOUND_MECHANICAL_LABELS = {
    "air_conditioner",
    "drilling",
    "engine_idling",
    "jackhammer",
}


def rms(signal):
    signal = np.asarray(signal)
    return float(np.sqrt(np.mean(signal ** 2)))


def select_urbansound_ids(dataset, test_fold, split, seed=42, n_val_folds=1, class_labels=None):
    all_folds = list(range(1, 11))
    if test_fold not in all_folds:
        raise ValueError(f"test_fold must be in {all_folds}, got {test_fold}")

    if split == "test":
        folds = [test_fold]
    else:
        all_folds.remove(test_fold)
        random.Random(seed).shuffle(all_folds)
        n_folds = len(all_folds)
        train_n_folds = n_folds - n_val_folds
        if split == "train":
            folds = all_folds[:train_n_folds]
        elif split == "val":
            folds = all_folds[train_n_folds:]
        else:
            raise ValueError(f"Invalid split: {split}")

    allowed_labels = set(class_labels) if class_labels is not None else DEFAULT_URBANSOUND_MECHANICAL_LABELS

    clip_id_pool = []
    for clip_id in dataset.clip_ids:
        clip = dataset.clip(clip_id)
        if clip.fold in folds and clip.class_label in allowed_labels:
            length = clip.freesound_end_time - clip.freesound_start_time
            if 3.99 <= length <= 4.01:
                clip_id_pool.append(clip_id)

    if len(clip_id_pool) < 2:
        raise RuntimeError("Not enough UrbanSound clips found to build pairs.")

    clip_id_pairs = []
    for i in range(len(clip_id_pool)):
        next_idx = (i + 1) % len(clip_id_pool)
        clip_id_pairs.append((clip_id_pool[i], clip_id_pool[next_idx]))

    return clip_id_pairs


def load_resampled_noise_pair(urbansound_dataset, noise_id_pair, target_sr):
    noise_id_1, noise_id_2 = noise_id_pair

    audio_1, sr_1 = urbansound_dataset.clip(noise_id_1).audio
    noise_1 = librosa.resample(audio_1, orig_sr=sr_1, target_sr=target_sr, res_type="soxr_mq")

    audio_2, sr_2 = urbansound_dataset.clip(noise_id_2).audio
    noise_2 = librosa.resample(audio_2, orig_sr=sr_2, target_sr=target_sr, res_type="soxr_mq")

    return np.concatenate([noise_1, noise_2], axis=0)


def mix_audio_with_noise(clean_audio, noise_audio, snr_db):
    clean_audio = np.asarray(clean_audio, dtype=np.float32)
    noise_audio = np.asarray(noise_audio, dtype=np.float32)

    if noise_audio.shape[0] < clean_audio.shape[0]:
        raise ValueError(
            "Concatenated noise is still shorter than the clean audio. "
            "Choose longer clips or change noise construction logic."
        )

    noise_audio = noise_audio[: clean_audio.shape[0]]

    clean_rms = rms(clean_audio)
    noise_rms = rms(noise_audio)
    if noise_rms == 0:
        raise ValueError("Selected noise audio has zero RMS.")

    scaling = clean_rms / (noise_rms * (10 ** (snr_db / 20)))
    scaled_noise = noise_audio * scaling

    mixed = clean_audio + scaled_noise
    peak = np.max(np.abs(mixed))
    if peak > 0:
        mixed = mixed / peak

    return mixed.astype(np.float32), scaled_noise.astype(np.float32)


def mix_audio_with_urbansound(clean_audio, urbansound_dataset, noise_id_pairs, snr_db, target_sr):
    noise_id_pair = random.choice(noise_id_pairs)
    noise_audio = load_resampled_noise_pair(urbansound_dataset, noise_id_pair, target_sr)
    mixed_audio, scaled_noise = mix_audio_with_noise(clean_audio, noise_audio, snr_db)
    return mixed_audio, scaled_noise, noise_id_pair