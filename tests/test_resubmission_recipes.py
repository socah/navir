import unittest
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes" / "resubmission"


class ResubmissionRecipeTests(unittest.TestCase):
    def test_refreshed_mobile_competitors_match_navir_policy(self):
        base = OmegaConf.load(RECIPES / "grid_unseen_shufflenetv2_dstcn.yaml")
        overlap = OmegaConf.merge(
            base, OmegaConf.load(RECIPES / "splits/navir_overlap.yaml"),
            OmegaConf.load(RECIPES / "architectures/mobilenetv2_bcresnet3.yaml"),
        )
        canonical = OmegaConf.load(ROOT / "recipes/paper/navir.yaml")
        for key in ("zarr_data_path", "idxs_path", "split_factor", "split_ratios",
                    "video_window_size", "video_frame_overlap", "audio_window_size",
                    "audio_window_count_policy", "tail_pad_video", "logmel_params"):
            self.assertEqual(overlap.data_params[key], canonical.data_params[key], key)
        self.assertIsNone(overlap.data_params.split_setting)
        self.assertEqual(overlap.model.visual_backbone, "mobilenet_v2")
        self.assertEqual(overlap.model.audio_backbone, "bcresnet")
        self.assertEqual(overlap.model.audio_base_channels, 24)
        self.assertEqual(overlap.training_params.epochs, 200)
        self.assertTrue(overlap.training_params.ctc_mask_infeasible)
        video = OmegaConf.merge(overlap, OmegaConf.load(RECIPES / "modalities/video.yaml"))
        self.assertFalse(video.model.use_audio)
        unseen = OmegaConf.merge(overlap, OmegaConf.load(RECIPES / "splits/navir_unseen.yaml"))
        self.assertEqual(unseen.data_params.expected_num_speakers, 6)
        self.assertEqual(unseen.data_params.split_factor, "speaker")
        self.assertIsNone(unseen.data_params.val_speakers)

    def test_primary_baseline_matches_grid_fairness_controls(self):
        baseline = OmegaConf.load(RECIPES / "grid_unseen_shufflenetv2_dstcn.yaml")
        paper = OmegaConf.load(ROOT / "recipes" / "paper" / "grid_unseen.yaml")
        controlled = (
            "zarr_data_path", "grid_data_path", "idxs_path", "batch_size", "split_factor", "split_setting",
            "val_speakers", "test_speakers", "exclude_speakers", "video_key", "audio_key",
            "video_window_size", "video_frame_overlap", "audio_window_size", "logmel_params",
            "urbansound_test_fold", "noise_aug_ratio", "audio_snr_db",
        )
        for key in controlled:
            with self.subTest(key=key):
                self.assertEqual(baseline.data_params[key], paper.data_params[key])
        self.assertEqual(baseline.model.visual_backbone, "shufflenet_v2")
        self.assertEqual(baseline.model.visual_width_mult, 0.5)
        self.assertEqual(baseline.model.temporal_type, "depthwise_tcn")
        self.assertEqual(baseline.training_params.epochs, 60)
        self.assertEqual(baseline.data_params.num_parallel_calls, 8)
        self.assertEqual(baseline.data_params.prefetch_buffer_size, 8)

    def test_architecture_modality_and_fusion_overlays(self):
        base = OmegaConf.load(RECIPES / "grid_unseen_shufflenetv2_dstcn.yaml")
        mobile = OmegaConf.merge(base, OmegaConf.load(RECIPES / "architectures" / "mobilenetv2_dstcn.yaml"))
        audio = OmegaConf.merge(base, OmegaConf.load(RECIPES / "modalities" / "audio.yaml"))
        mobile_video = OmegaConf.merge(
            base,
            OmegaConf.load(RECIPES / "architectures" / "mobilenetv2_dstcn.yaml"),
            OmegaConf.load(RECIPES / "modalities" / "video.yaml"),
        )
        gated = OmegaConf.merge(base, OmegaConf.load(RECIPES / "fusion" / "gated.yaml"))
        self.assertEqual(mobile.model.visual_backbone, "mobilenet_v2")
        self.assertEqual(mobile.training_params.epochs, 60)
        self.assertFalse(audio.data_params.use_video)
        self.assertFalse(audio.model.use_video)
        self.assertEqual(mobile_video.model.visual_backbone, "mobilenet_v2")
        self.assertTrue(mobile_video.model.use_video)
        self.assertFalse(mobile_video.model.use_audio)
        self.assertEqual(gated.model.fusion, "gated")

    def test_overlap_overlay_matches_paper_sentence_protocol(self):
        base = OmegaConf.load(RECIPES / "grid_unseen_shufflenetv2_dstcn.yaml")
        overlap = OmegaConf.merge(
            base, OmegaConf.load(RECIPES / "splits" / "grid_overlap.yaml")
        )
        paper = OmegaConf.load(ROOT / "recipes" / "paper" / "grid_overlap.yaml")
        self.assertEqual(overlap.data_params.split_factor, paper.data_params.split_factor)
        self.assertEqual(overlap.data_params.split_ratios, paper.data_params.split_ratios)
        self.assertIsNone(overlap.data_params.split_setting)
        for key in (
            "zarr_data_path", "grid_data_path", "idxs_path", "video_window_size",
            "video_frame_overlap", "audio_window_size", "logmel_params",
        ):
            with self.subTest(key=key):
                self.assertEqual(overlap.data_params[key], paper.data_params[key])

    def test_akida_fusion_overlays_target_modular_model_parameters(self):
        summed = OmegaConf.load(RECIPES / "akida" / "fusion" / "sum.yaml")
        gated = OmegaConf.load(RECIPES / "akida" / "fusion" / "gated.yaml")
        self.assertEqual(summed.model.fusion_mode, "sum")
        self.assertEqual(gated.model.fusion_mode, "gated")
        self.assertEqual(summed.model.fusion_dim, gated.model.fusion_dim)



    def test_audio_backbone_overlays_preserve_frontend_and_define_distinct_models(self):
        base = OmegaConf.load(RECIPES / "grid_unseen_shufflenetv2_dstcn.yaml")
        audio = OmegaConf.load(RECIPES / "modalities/audio.yaml")
        for name, backbone in (("frequency_preserving", "mobile"), ("bcresnet", "bcresnet"), ("bcresnet3", "bcresnet"), ("resnet18", "resnet18"), ("vgg", "vgg")):
            with self.subTest(name=name):
                config = OmegaConf.merge(base, audio, OmegaConf.load(RECIPES / f"architectures/audio_{name}.yaml"))
                self.assertFalse(config.data_params.use_video)
                self.assertFalse(config.model.use_video)
                self.assertEqual(config.model.audio_backbone, backbone)
                for key in ("audio_window_size", "video_window_size", "video_frame_overlap", "logmel_params", "audio_snr_db"):
                    self.assertEqual(config.data_params[key], base.data_params[key])
                if name in ("resnet18", "vgg"):
                    self.assertEqual(config.model.audio_output_dim, 512)
                    self.assertEqual(list(config.model.predictor_hidden_sizes), [512, 256])
                    self.assertEqual(config.training_params.epochs, 30)
                    self.assertEqual(config.training_params.lr_schedule, "plateau")
                else:
                    self.assertEqual(config.training_params, base.training_params)

    def test_akidanet18_control_uses_correct_feature_factory(self):
        base = OmegaConf.load(ROOT / "recipes/paper/grid_unseen.yaml")
        config = OmegaConf.merge(base, OmegaConf.load(ROOT / "recipes/paper/modalities/noisy_audio.yaml"),
                                OmegaConf.load(RECIPES / "akida/audio_akidanet18.yaml"))
        self.assertIsNone(config.model.module_params.image_enc)
        self.assertEqual(config.model.module_params.spec_enc._target_, "models.audio_backbones.akidanet18_audio_encoder")
        self.assertEqual(config.model.module_params.spec_enc.alpha, 0.5)
        self.assertEqual(config.training_params, base.training_params)

    def test_bcresnet3_changes_only_base_channels(self):
        smaller = OmegaConf.load(RECIPES / "architectures/audio_bcresnet.yaml")
        larger = OmegaConf.load(RECIPES / "architectures/audio_bcresnet3.yaml")
        self.assertEqual(smaller.model.audio_base_channels, 16)
        self.assertEqual(larger.model.audio_base_channels, 24)
        larger.model.audio_base_channels = 16
        self.assertEqual(smaller, larger)

if __name__ == "__main__":
    unittest.main()
