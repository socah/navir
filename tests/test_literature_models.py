import json
import os
import subprocess
import sys
import unittest

from tests.compat import REPRO_ROOT


INSPECT_SCRIPT = r"""
import json
from models.landmark_lip_reading import build_landmark_lip_reading
from models.hlr_net import build_hlr_net
from models.lipnet import build_lipnet

modules = build_landmark_lip_reading()
patch = modules["patch_encoder"]
result = {
    "conv3d": list(patch.get_layer("patch_enc_conv3d").output_shape),
    "pool3d": list(patch.get_layer("patch_enc_maxpool3d").output_shape),
    "conv2d_1": list(patch.get_layer("patch_enc_conv2d_1").output_shape),
    "conv2d_2": list(patch.get_layer("patch_enc_conv2d_2").output_shape),
    "relpos_fc1_input": modules["relpos_mlp"].get_layer("relpos_fc1").input_shape[-1],
    "hlr_params": build_hlr_net().count_params(),
    "lipnet_params": build_lipnet().count_params(),
}
print("LITERATURE_MODEL_RESULT=" + json.dumps(result, sort_keys=True))
"""


class LiteratureModelTests(unittest.TestCase):
    def test_wu_patch_downsampling_and_relative_positions_match_paper(self):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        completed = subprocess.run(
            [sys.executable, "-c", INSPECT_SCRIPT],
            cwd=REPRO_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        marker = "LITERATURE_MODEL_RESULT="
        line = next(line for line in completed.stdout.splitlines() if line.startswith(marker))
        self.assertEqual(
            json.loads(line[len(marker):]),
            {
                "conv3d": [None, 75, 12, 12, 64],
                "pool3d": [None, 75, 6, 6, 64],
                "conv2d_1": [None, 75, 3, 3, 128],
                "conv2d_2": [None, 75, 2, 2, 256],
                "relpos_fc1_input": 38,
                "hlr_params": 4914364,
                "lipnet_params": 4571388,
            },
        )


if __name__ == "__main__":
    unittest.main()
