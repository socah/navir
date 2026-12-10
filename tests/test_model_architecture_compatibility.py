import json
import os
import subprocess
import sys
import unittest

from tests.compat import ORIGINAL_AVAILABLE, ORIGINAL_ROOT, REPRO_ROOT


INSPECT_SCRIPT = r"""
import json
import sys
from omegaconf import OmegaConf
from models.modular_model import ModularModel

recipe = OmegaConf.load(sys.argv[1])
model = ModularModel(
    vocab_size=52,
    n_frames=recipe.data_params.video_window_size,
    module_params=recipe.model.module_params,
)
result = {
    "image": [model.image_encoder.count_params(), model.image_encoder.output_shape[-1]],
    "spec": [model.spec_encoder.count_params(), model.spec_encoder.output_shape[-1]],
    "video": [
        model.video_encoder.encoder.count_params(),
        model.video_encoder.encoder.output_shape[-1],
    ],
    "predictor": [model.predictor.count_params(), model.predictor.output_shape[-1]],
}
print("NAVIR_COMPAT_RESULT=" + json.dumps(result, sort_keys=True))
"""


def inspect_architecture(repo_root, recipe):
    env = dict(os.environ)
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    completed = subprocess.run(
        [sys.executable, "-c", INSPECT_SCRIPT, str(recipe)],
        cwd=repo_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    marker = "NAVIR_COMPAT_RESULT="
    line = next(line for line in completed.stdout.splitlines() if line.startswith(marker))
    return json.loads(line[len(marker) :])


class ModelArchitectureCompatibilityTests(unittest.TestCase):
    def test_navir_module_shapes_and_parameters_match_original(self):
        recipe = REPRO_ROOT / "recipes" / "paper" / "navir.yaml"
        refactored = inspect_architecture(REPRO_ROOT, recipe)
        if ORIGINAL_AVAILABLE:
            self.assertEqual(refactored, inspect_architecture(ORIGINAL_ROOT, recipe))
        self.assertEqual(
            refactored,
            {
                "image": [259144, 128],
                "spec": [357832, 512],
                "video": [87616, 128],
                "predictor": [177460, 52],
            },
        )


if __name__ == "__main__":
    unittest.main()
