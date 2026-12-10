"""Subset numerical/operator checks on transferred float/TFLite artifacts (not full WER)."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from utils.inference_backends import KerasRunner, TFLiteRunner
    from utils.experiment_provenance import sha256_file
    reference = KerasRunner(str(args.bundle / "checkpoint"))
    metadata = json.loads((args.bundle / "workload/neural_inputs.npz.json").read_text())
    report = {"scope": "Transferred timing subset numerical parity; not full task accuracy", "samples": metadata["samples"],
              "keras_sha256": sha256_file(args.bundle / "checkpoint/model.keras"), "variants": {}}
    with np.load(args.bundle / "workload/neural_inputs.npz", allow_pickle=False) as data:
        references = []
        inputs = []
        for number in range(metadata["samples"]):
            suffix = f"{number:06d}"
            value = (data[f"video_{suffix}"], data[f"audio_{suffix}"])
            inputs.append(value)
            references.append(reference.predict(value))
        for precision in ("fp32", "int8"):
            model = args.bundle / f"model_{precision}.tflite"
            if not model.is_file():
                continue
            runner = TFLiteRunner(str(model), num_threads=1)
            probes = []
            for value, expected in zip(inputs, references):
                actual = runner.predict(value)
                if actual.shape != expected.shape or not np.all(np.isfinite(actual)):
                    raise ValueError("Output shape/nonfinite numerical failure")
                matches = bool(np.allclose(expected, actual, rtol=1e-3, atol=1e-3))
                probes.append({"max_absolute_error": float(np.max(np.abs(expected - actual))),
                               "argmax_agreement": float(np.mean(np.argmax(expected, axis=-1) == np.argmax(actual, axis=-1))),
                               "allclose_1e_minus_3": matches})
                if precision == "fp32" and not matches:
                    raise ValueError("FP32 TFLite/Keras parity exceeds 1e-3 tolerance")
            tensors = runner.interpreter.get_tensor_details()
            audit = runner.precision_audit
            report["variants"][precision] = {"sha256": sha256_file(model), "probes": probes,
                "internal_precision": audit["internal_precision"],
                "floating_point_operators": audit["floating_point_operators"],
                "operators": [op["op_name"] for op in runner.interpreter._get_ops_details()],
                "tensor_dtypes": {dtype: sum(str(t["dtype"].__name__) == dtype for t in tensors)
                                  for dtype in sorted({str(t["dtype"].__name__) for t in tensors})}}
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
    print(f"Saved subset parity/operator report: {args.output}")
