import threading
import unittest

import numpy as np

from dataset.dataset_sentence import SentenceDataset
from utils.memory_cache import PartialMemoryCache, resolve_cache_limit, select_cache_keys


class PartialMemoryCacheTests(unittest.TestCase):
    def test_fraction_and_optional_item_cap_resolve_limit(self):
        self.assertEqual(resolve_cache_limit(100, fraction=0.25), 25)
        self.assertEqual(resolve_cache_limit(100, item_limit=10, fraction=0.25), 10)
        self.assertEqual(resolve_cache_limit(100, item_limit=150), 100)
        self.assertEqual(resolve_cache_limit(3, fraction=0.01), 1)

    def test_invalid_cache_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            resolve_cache_limit(100, fraction=1.1)
        with self.assertRaisesRegex(ValueError, ">= 0"):
            resolve_cache_limit(100, item_limit=-1)

    def test_key_selection_is_stable_and_bounded(self):
        keys = [("speaker", str(index)) for index in range(20)]
        selected = select_cache_keys(reversed(keys), 5)
        self.assertEqual(selected, select_cache_keys(keys, 5))
        self.assertEqual(len(selected), 5)

    def test_only_selected_keys_are_cached(self):
        cache = PartialMemoryCache({"cached"})
        loads = {"cached": 0, "uncached": 0}

        def load(key):
            loads[key] += 1
            return np.ones(4, dtype=np.float32)

        for _ in range(2):
            cache.get_or_load("cached", lambda: load("cached"))
            cache.get_or_load("uncached", lambda: load("uncached"))

        self.assertEqual(loads, {"cached": 1, "uncached": 2})
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.bytes, 16)

    def test_parallel_reads_return_the_cached_value(self):
        cache = PartialMemoryCache({"sample"})
        results = []

        def read():
            results.append(cache.get_or_load("sample", lambda: np.arange(3)))

        threads = [threading.Thread(target=read) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(cache), 1)
        self.assertTrue(all(np.array_equal(value, [0, 1, 2]) for value in results))

    def test_dataset_warmup_populates_selected_entries(self):
        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.split = "train"
        dataset.num_parallel_calls = 2
        dataset.sample_idxs = [
            {"speaker": "s1", "sample_group": "", "sample": "a"},
            {"speaker": "s1", "sample_group": "", "sample": "b"},
        ]
        dataset.audio_cache_total = 2
        dataset.video_cache_total = 2
        dataset.noise_cache_total = 2
        dataset.audio_memory_cache = PartialMemoryCache({("s1", "", "a")})
        dataset.video_memory_cache = PartialMemoryCache({("s1", "", "b")})
        dataset.noise_memory_cache = PartialMemoryCache({"noise-a"})
        dataset.audio_key = None
        dataset.urbansound_test_fold = None
        dataset._resolve_sample_group = lambda *args: None
        dataset._load_audio = lambda sample, speaker, group, sample_id: (
            dataset.audio_memory_cache.get_or_load(
                (speaker, group, sample_id), lambda: np.ones(4, dtype=np.float32)
            )
        )
        dataset._load_noise_audio = lambda clip_id: dataset.noise_memory_cache.get_or_load(
            clip_id, lambda: np.ones(8, dtype=np.float32)
        )
        dataset._load_video = lambda sample, speaker, group, sample_id: (
            dataset.video_memory_cache.get_or_load(
                (speaker, group, sample_id), lambda: np.ones((3, 2, 2, 3), dtype=np.uint8)
            )
        )

        dataset._warm_memory_cache()

        self.assertEqual(len(dataset.audio_memory_cache), 1)
        self.assertEqual(len(dataset.video_memory_cache), 1)
        self.assertEqual(len(dataset.noise_memory_cache), 1)
        self.assertIn("0.0 MiB", dataset.memory_cache_summary())

    def test_audio_cache_takes_precedence_over_video_cache(self):
        self.assertEqual(SentenceDataset._sample_cache_modality(True, True), "audio")
        self.assertEqual(SentenceDataset._sample_cache_modality(False, True), "audio")
        self.assertEqual(SentenceDataset._sample_cache_modality(True, False), "video")

    def test_video_loader_caches_only_selected_cropped_frames(self):
        class Array:
            def __init__(self):
                self.loads = 0

            def __getitem__(self, key):
                self.loads += 1
                return np.ones((3, 2, 2, 3), dtype=np.uint8)

        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.video_key = "lips_mediapipe"
        cached = Array()
        uncached = Array()
        dataset.video_memory_cache = PartialMemoryCache({("s1", "", "cached")})

        for _ in range(2):
            dataset._load_video(
                {"lips_mediapipe": cached}, "s1", "", "cached"
            )
            dataset._load_video(
                {"lips_mediapipe": uncached}, "s1", "", "uncached"
            )

        self.assertEqual(cached.loads, 1)
        self.assertEqual(uncached.loads, 2)

    def test_precomputed_audio_uses_audio_cache(self):
        class Array:
            def __init__(self):
                self.loads = 0

            def __getitem__(self, key):
                self.loads += 1
                return np.ones((4, 112), dtype=np.float32)

        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.audio_key = "audio_50k_spectrogram"
        audio = Array()
        dataset.audio_memory_cache = PartialMemoryCache({("s1", "", "sample")})

        for _ in range(2):
            dataset._load_precomputed_audio(
                {"audio_50k_spectrogram": audio}, "s1", "", "sample"
            )

        self.assertEqual(audio.loads, 1)

    def test_computed_spectrogram_is_cached_instead_of_raw_audio(self):
        dataset = SentenceDataset.__new__(SentenceDataset)
        dataset.audio_key = None
        dataset.urbansound_test_fold = None
        dataset.noise_seed = None
        dataset.logmel_params = {}
        dataset.audio_memory_cache = PartialMemoryCache({("s1", "", "sample")})
        reads = []
        dataset._read_clean_audio = lambda *args: reads.append(args) or np.ones(8, dtype=np.float32)

        with unittest.mock.patch(
            "dataset.dataset_sentence.audio_to_logmel",
            return_value=np.ones((112, 4), dtype=np.float32),
        ) as transform:
            first = dataset._load_audio({}, "s1", "", "sample")
            second = dataset._load_audio({}, "s1", "", "sample")

        self.assertEqual(len(reads), 1)
        transform.assert_called_once()
        self.assertEqual(first.shape, (4, 112))
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
