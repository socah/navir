"""The experiment registry reproduces the paper's recipes and epoch rule."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from omegaconf import OmegaConf

from scripts import experiments


class ExperimentRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        patcher = mock.patch.object(experiments, 'RECIPES', self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def recipe(self, name):
        return OmegaConf.load(self.root / f'{name}.yaml')

    def test_epoch_rule(self):
        self.assertEqual(experiments.budgets('grid_unseen', 'clean_audio'), (30, 15))
        self.assertEqual(experiments.budgets('grid_overlap', 'clean_audio_video'), (30, 15))
        self.assertEqual(experiments.budgets('grid_unseen', 'noisy_audio_video'), (100, 100))
        self.assertEqual(experiments.budgets('grid_overlap', 'video'), (100, 100))
        self.assertEqual(experiments.budgets('navir', 'clean_audio'), (200, 200))

    def test_resolved_recipes_apply_budgets_and_ablations(self):
        experiments.resolve_recipes()
        self.assertEqual(self.recipe('paper_grid_unseen_clean_audio').training_params.epochs, 30)
        self.assertEqual(self.recipe('paper_grid_unseen_clean_audio_qat').training_params.epochs, 15)
        self.assertEqual(self.recipe('paper_grid_unseen_video').training_params.epochs, 100)
        self.assertEqual(self.recipe('paper_navir_noisy_audio_video_qat').training_params.epochs, 200)
        self.assertEqual(self.recipe('paper_navir_noisy_audio_video_qat').experiment_name,
                         'paper/navir/noisy_audio_video_qat')
        window = self.recipe('ablation_window_12_5')
        self.assertEqual(window.training_params.epochs, 30)
        self.assertEqual(window.data_params.video_window_size - window.data_params.video_frame_overlap, 5)
        self.assertFalse(window.data_params.use_audio)
        context = self.recipe('ablation_audio_48').data_params
        self.assertEqual((context.audio_window_size, context.audio_window_reference_size), (48, 72))
        self.assertEqual(self.recipe('ann_grid_unseen_av').training_params.epochs, 60)
        self.assertEqual(self.recipe('ann_navir_overlap_av').training_params.epochs, 200)
        self.assertEqual(self.recipe('paper_navir_cv_fold_03_noisy_audio_video').data_params.speaker_fold, 3)

    def test_default_uses_one_seed_and_extra_seeds_are_optional(self):
        self.assertEqual(experiments.DEFAULT_SEED, 42)
        scripts = self.root / 'scripts'
        arguments = mock.Mock(stage='train', missing=True, seeds=[42], only='^paper_navir_video$')
        with mock.patch.object(experiments, 'SCRIPTS', scripts):
            experiments.write_script(arguments)
        lines = (scripts / 'train_missing.sh').read_text().splitlines()
        self.assertEqual(sum('--seed 42 --missing' in line for line in lines), 3)
        self.assertFalse(any('--seed 43' in line for line in lines))

    def test_best_checkpoint_ignores_result_files_and_invalid_scores(self):
        checkpoints = self.root / 'checkpoints'
        for name in ('best_epoch_1_score_2.0', 'best_epoch_2_score_1.0', 'best_epoch_3_score_1.0', 'best_epoch_4_score_nan'):
            (checkpoints / name).mkdir(parents=True)
            (checkpoints / name / 'model.keras').touch()
        (checkpoints / 'best_epoch_5_score_0.5').mkdir()  # No model inside.
        (checkpoints / 'best_epoch_6_score_7_beam_results.txt').touch()
        self.assertEqual(experiments.best_checkpoint(self.root).name, 'best_epoch_3_score_1.0')

    def test_only_limits_bundles_and_does_not_require_other_models(self):
        with mock.patch.object(experiments, 'artifacts_for', side_effect=lambda experiment, seed: {
                stage: (self.root, self.root / stage) for stage in ('float', 'qat')}) as lookup:
            selected = experiments.bundles(42, '^paper_navir_video$')
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual({bundle.label for bundle in selected}, {
            f'paper_navir_video_s42_clean_{kind}' for kind in ('tflite', 'neural', 'components')})

    def test_meter_failure_tells_the_operator_to_power_cycle(self):
        bundle = experiments.Bundle('label', 'paper_navir_video', self.root, self.root, 'clean', 'qat', [('qat', 1)])
        arguments = mock.Mock(seed=42, only=None, missing=False, host='h', meter_host='local', meter_device=None)
        for error, expected in ((RuntimeError('FNB58 stream stalled for more than five seconds'), SystemExit),
                                (RuntimeError('Pi benchmark failed'), RuntimeError)):
            with self.subTest(error=str(error)), mock.patch.object(experiments, 'ARTIFACTS', self.root), \
                    mock.patch.object(experiments, 'bundles', return_value=[bundle]), \
                    mock.patch('scripts.pi.pi_experiments.ensure_pi_idle'), \
                    mock.patch('scripts.pi.pi_experiments.open_meter', side_effect=error):
                with self.assertRaises(expected) as caught:
                    experiments.pi_measure(arguments, 'measure')
                if expected is SystemExit:
                    self.assertIn('Power-cycle', str(caught.exception))
                    self.assertIn('pi-measure-missing', str(caught.exception))

    def test_pi_setup_only_installs_the_environment(self):
        from scripts.pi import pi_experiments as pi
        with mock.patch.object(pi, 'workspace', return_value='/pi'), mock.patch.object(pi, 'run') as run, \
                mock.patch.object(pi, 'source_release', return_value='/pi/releases/x'), \
                mock.patch.object(pi, 'prepare') as prepare:
            pi.setup(pi.parse_args(['setup', '--host', 'raspberry']))
        run.assert_called_once()
        prepare.assert_not_called()

    def test_run_lookup_links_float_quantized_and_qat(self):
        runs = self.root / 'logs/runs'

        def run(folder, name, seed, quantize, resume, status='completed', checkpoints=()):
            path = runs / folder / name
            (path / 'checkpoints').mkdir(parents=True)
            (path / 'run_metadata.json').write_text(json.dumps(
                {'arguments': {'seed': seed, 'quantize': quantize, 'resume_checkpoint': resume}}))
            (path / 'training_status.json').write_text(json.dumps({'status': status}))
            for checkpoint in checkpoints:
                (path / 'checkpoints' / checkpoint).mkdir()
                (path / 'checkpoints' / checkpoint / 'model.keras').touch()
            return path

        float_run = run('m', '1_float', 42, False, None, checkpoints=('best_epoch_9_score_2.0', 'best_epoch_3_score_1.5'))
        run('m', '0_other_seed', 43, False, None, checkpoints=('best_epoch_1_score_0.1',))
        run('m', '2_interrupted', 42, False, None, status='running')
        best = float_run / 'checkpoints/best_epoch_3_score_1.5'
        ptq = run('m', '3_ptq', 42, True, str(best), status='quantized_only', checkpoints=('quantized_only',))
        qat = run('m_qat', '4_qat', 42, True, str(ptq / 'checkpoints/quantized_only'),
                  checkpoints=('best_epoch_1_score_3.0',))
        experiment = experiments.Experiment('m', 'm', [], qat=True)
        with mock.patch.object(experiments, 'ARTIFACTS', self.root):
            stages = experiments.artifacts_for(experiment, 42)
        self.assertEqual(stages['float'], (float_run, best))
        self.assertEqual(stages['ptq'][0], ptq)
        self.assertEqual(stages['qat'][0], qat)


if __name__ == '__main__':
    unittest.main()
