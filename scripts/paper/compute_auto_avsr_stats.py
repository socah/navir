"""Analytic Auto-AVSR V base complexity; no checkpoint download or WER rerun.

Full model parameters and encoder+CTC+attention-decoder MACs for one
autoregressive hypothesis at an explicitly specified target length. Includes
the release's output-cache behavior; beam search is outside this workload.
Architecture: official v1.0.0 release, pinned below. AVSRBench does not identify
its exact checkpoint hash, so this is not a profile of its evaluated artifact.
"""

import argparse
import json
from pathlib import Path

REVISION = "30951b51f4608e0b135ee5eae54358b324356415"
SOURCE_BASE = f"https://github.com/mpc001/auto_avsr/blob/{REVISION}/"


def estimate(frames=75, crop=88, vocabulary=5049, decoder_steps=12):
    if min(frames, crop, vocabulary, decoder_steps) <= 0:
        raise ValueError("Input dimensions must be positive")
    # Official unigram5000_units.txt has 5047 units, plus blank and SOS/EOS.
    rows = []

    def add(name, parameters, macs):
        rows.append({"name": name, "parameters": parameters, "macs": macs})

    # Conv3D stem then ResNet-18, retaining all T frames.
    stem_size = (crop + 1) // 2
    spatial = (stem_size + 1) // 2
    stem_weights = 5 * 7 * 7 * 64
    add("visual_3d_stem", stem_weights + 4 * 64,
        frames * stem_size**2 * stem_weights)
    cin = 64
    for stage, cout in enumerate((64, 128, 256, 512)):
        for block in range(2):
            stride = 2 if stage > 0 and block == 0 else 1
            spatial = (spatial + stride - 1) // stride
            weights = 9 * cin * cout + 9 * cout**2
            parameters = weights + 8 * cout  # two BN affine/running states
            if cin != cout or stride != 1:
                weights += cin * cout
                parameters += cin * cout + 4 * cout
            add(f"resnet_stage{stage + 1}_block{block}", parameters,
                frames * spatial**2 * weights)
            cin = cout

    d, f, t, k = 768, 3072, frames, 31
    add("encoder_projection", 512 * d + d, t * 512 * d)
    # Relative-position projection uses 2T-1 positions; account for QK,
    # relative QP, and attention-times-V products, not just linear layers.
    ff_parameters = 2 * d * f + f + d
    attention_parameters = 5 * d**2 + 6 * d
    convolution_parameters = 3 * d**2 + k * d + 8 * d
    block_parameters = 2 * ff_parameters + attention_parameters + convolution_parameters + 10 * d
    block_macs = (4 * t * d * f + (4 * t + 2 * t - 1) * d**2
                  + (2 * t**2 + t * (2 * t - 1)) * d
                  + 3 * t * d**2 + t * k * d)
    add("conformer_12_blocks", 12 * block_parameters, 12 * block_macs)
    add("encoder_final_norm", 2 * d, 0)
    add("ctc_projection", d * vocabulary + vocabulary, t * d * vocabulary)
    encoder_parameters = sum(row["parameters"] for row in rows)
    # Six Transformer blocks: two MHA modules, one FFN, three layer norms.
    decoder_parameters = (vocabulary * d + 6 * (8 * d**2 + 8 * d + ff_parameters + 6 * d)
                          + 2 * d + d * vocabulary + vocabulary)
    encoder_macs = sum(row["macs"] for row in rows)
    # Released forward_one_step caches layer outputs, not projected K/V.
    # At step s, Q/output/FFN use one position, self K/V use s positions,
    # and source K/V are recomputed for T encoder positions. Count both
    # attention matrix products and vocabulary projection. No beam expansion.
    u = decoder_steps
    prefix_positions = u * (u + 1) // 2
    decoder_block_macs = ((4 * u + 2 * prefix_positions + 2 * u * t) * d**2
                          + 2 * (prefix_positions + u * t) * d + 2 * u * d * f)
    decoder_macs = 6 * decoder_block_macs + u * d * vocabulary
    add("attention_decoder", decoder_parameters, decoder_macs)
    macs = encoder_macs + decoder_macs
    return {
        "model": "Auto-AVSR visual-only base (official v1.0.0 architecture estimate)",
        "source_revision": REVISION,
        "sources": [SOURCE_BASE + path for path in (
            "configs/model/visual_backbone/resnet_conformer.yaml",
            "espnet/nets/pytorch_backend/backbones/conv3d_extractor.py",
            "espnet/nets/pytorch_backend/backbones/modules/resnet.py",
            "espnet/nets/pytorch_backend/transformer/encoder.py",
            "espnet/nets/pytorch_backend/transformer/attention.py",
            "espnet/nets/pytorch_backend/transformer/convolution.py",
            "espnet/nets/pytorch_backend/transformer/decoder.py",
            "espnet/nets/pytorch_backend/transformer/decoder_layer.py",
            "datamodule/transforms.py", "spm/unigram/unigram5000_units.txt",
        )],
        "input_shape": [1, frames, 1, crop, crop],
        "vocabulary_size": vocabulary,
        "parameters": sum(row["parameters"] for row in rows),
        "encoder_ctc_parameters": encoder_parameters,
        "attention_decoder_parameters": decoder_parameters,
        "decoder_steps": decoder_steps,
        "decoder_workload": "One autoregressive hypothesis, U scoring steps starting from SOS; layer-output cache but no projected K/V cache, as in v1.0.0; U=12 is a reference assumption, not a measured GRID token average",
        "parameter_scope": "Full V model, including decoder and BN affine/running state, excluding integer counters",
        "encoder_ctc_macs": encoder_macs,
        "attention_decoder_macs": decoder_macs,
        "macs_per_sentence": macs,
        "flops_per_sentence": 2 * macs,
        "ann_energy_per_sentence_mj": macs * 3.7e-9,
        "macs_per_sentence_lower_bound": encoder_macs,
        "flops_per_sentence_lower_bound": 2 * encoder_macs,
        "ann_energy_per_sentence_mj_lower_bound": encoder_macs * 3.7e-9,
        "energy_per_mac_pj": 3.7,
        "compute_scope": "Encoder + CTC + autoregressive six-layer attention decoder and vocabulary projection; includes neural projection recomputation in the released output-cache implementation; excludes beam search, normalization, activations, pooling, preprocessing, memory and host costs",
        "checkpoint_scope": "Architecture reconstruction, not a profile of the unidentified AVSRBench checkpoint",
        "wer_percent": 66.53,
        "wer_source": "https://arxiv.org/html/2609.10366v1#S4.T3",
        "wer_protocol": "AVSRBench Table III; visual-only; 3448h pretrained; no GRID fine-tuning; entire GRID corpus, not NAVIR unseen/overlap splits",
        "components": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[2] /
                        "paper/access_latex/generated/auto_avsr_video_stats.json"))
    parser.add_argument("--decoder-steps", type=int, default=12,
                        help="scoring steps for one autoregressive hypothesis (default: 12, a reference assumption)")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = estimate(decoder_steps=args.decoder_steps)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("parameters", "decoder_steps", "flops_per_sentence",
                                                 "ann_energy_per_sentence_mj")}, indent=2))
