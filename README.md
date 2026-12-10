# NAVIR: Neuromorphic Audio-Visual Speech Recognition

Code for the paper *NAVIR: Neuromorphic Audio-Visual Speech Recognition for Robust Human-Robot
Interaction on Edge Hardware*. It trains audio-visual, audio-only and video-only speech recognition
models, quantizes and converts them for the BrainChip AKD1000, and measures their accuracy and energy
on a Raspberry Pi 5.

The pipeline factorises recognition into separate modules that each fit the chip's constraints (no 3D
convolutions, recurrence or attention): a per-frame image encoder, a temporal video encoder, a
log-mel spectrogram encoder and a predictor head.

![NAVIR audio-visual speech recognition pipeline](paper/access_latex/figures/fig_pipeline.png)

Trained checkpoints are not distributed. The instructions below train models from scratch and reproduce
the paper's tables from your own results.

## Quick start

```bash
make setup      # create .venv with the locked BrainChip stack
make data       # download and preprocess GRID and UrbanSound8K
make index      # build the dataset indexes
make dry-run    # check the pipeline with one epoch, without touching real results
make help       # list every target
```

Set `DRY_RUN_EXPERIMENT` to choose the model for `make dry-run`; the default uses the NAVIR corpus, so on
GRID alone use `make dry-run DRY_RUN_EXPERIMENT=paper_grid_unseen_video`.

## Reproducing the paper

Each stage below writes its commands to `artifacts/experiment-scripts/<stage>.sh` and then runs them, so
you can read or edit a script before running it directly. Each `-missing` variant skips results that already
exist, which also resumes an interrupted stage.

| Step | Complete | Only what is missing |
|---|---|---|
| Train all models: float, quantization, QAT | `make train` | `make train-missing` |
| WER of every trained stage in Keras | `make evaluate` | `make evaluate-missing` |
| Build deployment bundles: TFLite and Akida | `make export` | |
| WER of TFLite exports | `make evaluate-exports` | `make evaluate-exports-missing` |
| WER in the Akida software runtime | `make evaluate-host` | `make evaluate-host-missing` |
| Install the Pi environment | `make pi-setup` | |
| WER with the encoders on the AKD1000 | `make evaluate-chip` | re-run to resume |
| Short Pi check, without the meter | `make pi-smoke` | |
| Pi timing and energy with the FNB58 meter | `make pi-measure` | `make pi-measure-missing` |
| Rebuild the paper's tables and PDF | `make tables LATEST=1 && make paper` | |

Training uses one seed (42) by default. Add repeats with `SEEDS="42 43 44"`. Select experiments with a
regular expression, for example `make train-missing ONLY='^paper_grid_unseen_'`; this also applies to the export
and Pi stages, which cover the deployed models only. `make list` shows all names.

### Experiments

`scripts/experiments.py` is the single definition of what the paper trains:

| Family | Models | Epochs (float / QAT) |
|---|---|---|
| `paper_{grid_unseen,grid_overlap}_*` | clean A, clean AV | 30 / 15 |
| `paper_{grid_unseen,grid_overlap}_*` | noisy A, noisy AV, V | 100 / 100 |
| `paper_{navir,navir_unseen}_*` | all five modalities | 200 / 200 |
| `paper_navir_cv_fold_*` | noisy AV on leave-one-speaker-out folds (float) | 200 |
| `ablation_*` | fusion, window and audio-context ablations (float) | 30 |
| `ann_*` | MobileNetV2 and ShuffleNetV2 conventional baselines (float) | 60 on GRID, 200 on NAVIR |

Base settings are in `recipes/`, which `make recipes` merges into `artifacts/resolved-recipes/`. Results go to
`artifacts/logs/runs/` (training) and `artifacts/evaluation/generated/` (reports).

`make tables` without `LATEST=1` selects the exact runs behind the published paper, which only exist on the
authors' machines. With your own results, always pass `LATEST=1`.

## Setup

```bash
make setup PROFILE=full    # training, evaluation and conversion (GPU supported)
make setup PROFILE=edge    # inference and deployment
make setup PROFILE=minimal # core package set
```

The environment uses Python 3.11 and these locked packages:

```text
akida==2.18.2  akida-models==1.12.0  cnn2snn==2.18.2  quantizeml==1.1.1
tensorflow==2.19.0  tf-keras==2.19.0
```

`scripts/setup/setup_venv.sh --help` lists options such as a dry run or a custom environment location. Experiments
call `.venv/bin/python` unless you set `PYTHON`.

## Data

- **GRID.** `make data-grid` downloads the corpus, excluding speaker 21, whose video is unavailable, and
  extracts lip crops with MediaPipe.
- **UrbanSound8K.** `make data-urbansound` downloads the noise corpus. Machinery classes are mixed into the
  audio during training at -15 to 0 dB, and fold 1 is held out for evaluation.
- **NAVIR.** The robot-command corpus is private, so `paper_navir_*` and `ann_navir_*` experiments need your
  own recordings. The tools to create a compatible corpus are included:

  ```bash
  python NAVIR_dataset/parse_commands.py
  make record-navir RECORDING=session_01_speaker_01
  make data-navir
  ```

`make index` builds the indexes in `artifacts/indexes/`. It expects both corpora, so with GRID only, run the
first command of the `index` target directly. `scripts/training/generate_navir_fold_mapping.py` maps speakers to folds.

Default paths can be changed with the environment variables `GRID_ZARR`, `GRID_RAW`, `GRID_INDEX` and
`EXPERIMENT_LOGS`.

## Raspberry Pi and AKD1000

The measurements use a Raspberry Pi 5 (16 GB) with the AKD1000 on an M.2 HAT. Accuracy and energy need
different setups:

- **SSH.** The Pi must be reachable with key-based SSH as `raspberry`, or set `PI_HOST`. Everything is
  installed under `~/navir_pi_v2` on the Pi by `make pi-setup`.
- **Power meter.** A FNIRSI FNB58 USB meter sits in line with the Pi's supply, and its logging cable connects
  to the workstation, so logging does not load the Pi. Install `scripts/pi/70-navir-fnb58.rules` in
  `/etc/udev/rules.d/` for access to the meter. If the meter mounts as a USB drive and blocks logging,
  run `scripts/pi/disable_fnb_mount.sh`. Choose the device with `METER_DEVICE=/dev/hidrawN`.

Each measurement records 300 s of idle power, 30 s of settling and 300 s of inference over 12 recordings. All
jobs run in one meter session. Keep peripherals unchanged during a session. Finished jobs are recorded, so
`make pi-measure-missing` resumes after an interruption. If the meter freezes, power-cycle it first.

`make evaluate-chip` needs no meter. It uploads preprocessed inputs, so the Pi needs no dataset. Allow about
3 hours and 7 GB of local disk for all models.

## How deployment works

Conversion is explained in comments in `utils/akida_component_units.py` and `utils/akida_mapping_repairs.py`.
In short:

- Each trained component is quantized (8/4/4 for sensor-facing encoders, 4/4/4 otherwise), fine-tuned with QAT
  and converted separately. Features pass between components through the host in real-valued units.
- Audio-visual predictors stay as Keras QAT models on the Pi CPU, because the two feature branches use
  different quantization grids. AV deployment is therefore hybrid.
- Akida software results do not always match the chip exactly, so `make evaluate-chip` measures on the device.
  See the paper's Section on recognition in the deployed runtimes.

## Live demonstration

```bash
python scripts/demo/live_demo.py --model-path /path/to/qat/checkpoint --mode akida
```

Use `--mode cpu` (Akida host-SNN runtime) or `--mode tflite` (with a `.tflite` file or bundle directory)
without a chip, and add `--xarm-ip ADDRESS` to dispatch recognized commands to a uFactory xArm 6. On the
Raspberry Pi, pass `--window-size 960x540` to reduce display overhead and keep live lip tracking responsive.
Run `--help` for the camera, microphone and windowing options. Copy `config.example.yaml` to `config.yaml`
for local defaults.

## Repository layout

```text
scripts/experiments.py   Registry of experiments and driver of all pipeline stages
scripts/setup/           Python environment creation and dependency locking
scripts/training/        Training and NAVIR speaker folds
scripts/evaluation/      WER in Keras, TFLite, the Akida runtime and on the AKD1000
scripts/deployment/      TFLite export and Akida component conversion
scripts/pi/              Raspberry Pi setup, bundles, measurements and FNB58 meter files
scripts/paper/           Paper tables and figure, complexity and firing-rate figures
scripts/demo/            Live robot demonstration
models/                  Modular model, conventional baselines, deployed Akida pipeline
utils/                   Akida conversion, decoders, metrics, measurement and meter support
dataset/, data_gen/      Data loading and GRID/UrbanSound preparation
NAVIR_dataset/           Recording and preparation tools for the command corpus
benchmarking/            Runtime benchmark executed on the Pi
recipes/                 Base experiment settings
paper/access_latex/      Manuscript, with tables generated by scripts/paper/build_paper_tables.py
tests/                   Unit tests (make test)
```

Complexity figures for the literature models come from `scripts/paper/compute_*_stats.py` and firing rates from
`scripts/paper/compute_sparsity.py`.

## Citation

If you use this code, please cite the paper. Bibliographic details will be added on publication.

## License

MIT. See [LICENSE](LICENSE).
