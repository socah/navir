"""Per-sentence component inference and the paced measurement loop."""
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.word_predictor_multimodal import WordPredictorMMModel
from scripts.pi.measure_scheduling import COMPARISON, CORE, MODELS, jobs
from utils.runtime_measurements import ManualMeterControl, measure_forward_calls


class FakeLayers:
    """Stands in for a Keras video encoder, which declares its input layout."""
    def __init__(self, video_shape):
        self.input_shape = video_shape


def fake_model(video_shape=(None, 4, 1, 3), audio=True):
    model = WordPredictorMMModel.__new__(WordPredictorMMModel)
    model.image_encoder, model.spec_encoder, model.predictor = 'image', 'spec' if audio else None, 'head'
    model.video_encoder = FakeLayers(video_shape)

    def run(component, values):
        values = np.asarray(values)
        if component == 'image':
            return values.mean(axis=(1, 2)) * np.array([1.0, 2.0, 3.0])
        if component is model.video_encoder:
            return values.reshape(len(values), -1).cumsum(axis=1)[:, -2:]
        if component == 'spec':
            return values.reshape(len(values), -1).sum(axis=1, keepdims=True)
        return values.reshape(len(values), -1) * 2 + 1
    model._run_model = run
    return model


class SentenceBatchTest(unittest.TestCase):
    def check(self, video_shape, audio):
        model = fake_model(video_shape, audio)
        rng = np.random.default_rng(0)
        frames = rng.random((5, 8, 8, 4), dtype=np.float32)
        spec = rng.random((5, 6, 6, 1), dtype=np.float32) if audio else None
        batched = np.asarray(model.predict_preprocessed_batch(frames, spec))
        separate = np.concatenate([model.predict_preprocessed(frames[i], spec[i] if audio else None)
                                   for i in range(5)])
        self.assertEqual(batched.shape[0], 5)
        np.testing.assert_allclose(batched, separate, rtol=1e-5)

    def test_matches_per_window_forward(self):
        self.check((None, 4, 1, 3), True)
        self.check((None, 4, 1, 3), False)

    def test_matches_with_transposed_temporal_layout(self):
        self.check((None, 1, 4, 3), True)


class PacingTest(unittest.TestCase):
    def test_paced_loop_holds_the_period_and_counts_misses(self):
        events = []
        started = time.perf_counter()
        latencies, wall = measure_forward_calls(lambda value: time.sleep(value), [0.0, 0.03], 4, warmup=0,
                                                on_measurement_event=events.append, periods=[0.01, 0.01])
        self.assertEqual(len(latencies), 4)
        self.assertGreaterEqual(time.perf_counter() - started, 0.07)
        end = next(event for event in events if event['event'] == 'measurement_end')
        self.assertEqual(end['missed_deadlines'], 2)

    def test_unpaced_loop_reports_no_pacing_field(self):
        events = []
        measure_forward_calls(lambda value: None, ['a'], 2, warmup=0, on_measurement_event=events.append)
        self.assertNotIn('missed_deadlines', next(e for e in events if e['event'] == 'measurement_end'))

    def test_rejects_periods_not_matching_inputs(self):
        with self.assertRaises(ValueError):
            measure_forward_calls(lambda value: None, ['a'], 1, warmup=0, periods=[0.1, 0.1])

    def test_stop_interrupts_a_paced_sleep(self):
        read, write = os.pipe()
        os.write(write, b'run\nstart\n')
        control = ManualMeterControl(os.fdopen(read))

        def predict(_):
            os.write(write, b'stop\n')
        started = time.perf_counter()
        latencies, _ = measure_forward_calls(predict, ['a'], 1, warmup=0, manual_control=control, periods=[30.0])
        self.assertEqual(len(latencies), 1)
        self.assertLess(time.perf_counter() - started, 5)
        os.close(write)


class CampaignTest(unittest.TestCase):
    def test_core_sessions_come_first_and_names_are_unique(self):
        listed = jobs(5.0)
        names = [job[0] for job in listed]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), len(MODELS) * (len(CORE) + len(COMPARISON)))
        self.assertTrue(all(job[3] in ('akida', 'int8') for job in listed[:len(MODELS) * len(CORE)]))
        self.assertEqual([job[5] for job in listed if job[3] == 'akida' and job[4] == 'sentence'][:2], [None, 5.0])


    def test_forward_jobs_cover_each_chip_component_once(self):
        from scripts.pi.measure_scheduling import FORWARD_COMPONENTS, forward_jobs
        listed = forward_jobs()
        self.assertEqual(len({job[0] for job in listed}), sum(map(len, FORWARD_COMPONENTS.values())))
        self.assertTrue(all(job[3] == 'akida' and job[4] == 'window' and job[5] is None for job in listed))
        self.assertNotIn('head', [job[6] for job in listed if job[1].endswith('_av')])


class ProfileSummaryTest(unittest.TestCase):
    def test_fit_uses_single_sequence_components_only(self):
        import json
        import tempfile
        from scripts.pi.profile_akd1000 import summarize

        def component(size_kb, repeat, sequences=1):
            # Reprogramming takes 5 ms plus 20 us per KB in this synthetic profile.
            return {'in_pipeline_ms': repeat + 5 + 0.02 * size_kb, 'repeat_ms': repeat,
                    'sequences': sequences, 'program_bytes': [size_kb * 1024] * sequences}
        profile = {'bundle': 'b', 'per_window': {'pipeline_ms': 100.0, 'components': {
                       'image': component(1000, 40, sequences=3), 'video': component(100, 1),
                       'head': component(300, 1)}},
                   'batching': {'image_encoder_ms_per_window': 13.0, 'identical_recordings': 1, 'recordings': 1,
                                'max_abs_diff': 0.0, 'per_window_ms_per_window': 100.0, 'batched_ms_per_window': 20.0}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'p.json'
            path.write_text(json.dumps(profile))
            result = summarize([path])
        self.assertEqual(result['reprogramming_fit']['components'], 2)
        self.assertAlmostEqual(result['reprogramming_fit']['intercept_ms'], 5.0, places=2)
        self.assertAlmostEqual(result['reprogramming_fit']['slope_us_per_kb'], 20.0, places=2)
        self.assertEqual(result['models']['b']['multi_sequence_image_encoder_ms'], 40)


if __name__ == '__main__':
    unittest.main()
