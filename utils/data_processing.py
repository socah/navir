import librosa
import numpy as np
import random
import warnings
import os

from utils.audio_augmentation import mix_audio_with_noise

def audio_to_logmel(audio, sr=50000, n_fft=2048, hop_length=512, n_mels=112, fmin=20, fmax=None):
    if fmax is None:
        fmax = sr // 2
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0
    )
    return librosa.power_to_db(mel_spec, ref=np.max)


def rms(signal):
        return np.sqrt(np.mean(signal**2))

def get_urbansound_sample_spectrogram(
        grid_dataset_path,
        urbansound_dataset,
        noise_id_pool,
        speaker,
        sample_id,
        logmel_params,
        desired_snr_db=-10,
        add_noise_prob=1,
        grid_audio=None,
        audio_sample_rate=50000,
        random_seed=None,
        noise_audio_loader=None,
):
    # Load grid audio if not provided
    if grid_audio is None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            grid_audio, sr = librosa.load(
                os.path.join(grid_dataset_path, speaker, 'audio_50k', f'{sample_id}.wav'),
                sr=audio_sample_rate,
                mono=True,
            )

    rng = random if random_seed is None else random.Random(random_seed)
    if rng.random() < add_noise_prob:
        if isinstance(desired_snr_db, list):
            desired_snr_db = rng.choice(desired_snr_db)

        noise_id_pair = rng.choice(noise_id_pool)
        noise_id_1, noise_id_2 = noise_id_pair
        if noise_audio_loader is None:
            audio_1, sr_1 = urbansound_dataset.clip(noise_id_1).audio
            upsampled_noise_1 = librosa.resample(audio_1, orig_sr=sr_1, target_sr=audio_sample_rate, res_type='soxr_mq')
        else:
            upsampled_noise_1 = noise_audio_loader(noise_id_1)

        if upsampled_noise_1.shape[0] < grid_audio.shape[0]:
            if noise_audio_loader is None:
                audio_2, sr_2 = urbansound_dataset.clip(noise_id_2).audio
                upsampled_noise_2 = librosa.resample(audio_2, orig_sr=sr_2, target_sr=audio_sample_rate, res_type='soxr_mq')
            else:
                upsampled_noise_2 = noise_audio_loader(noise_id_2)
            upsampled_noise = np.concatenate([upsampled_noise_1, upsampled_noise_2])
        else:
            upsampled_noise = upsampled_noise_1

        mixed, _ = mix_audio_with_noise(grid_audio, upsampled_noise, desired_snr_db)
    else:
        mixed = grid_audio

    # Compute the log-mel spectrogram of the mixed audio.
    logmel_spec = audio_to_logmel(mixed, **logmel_params)
    return logmel_spec.T
