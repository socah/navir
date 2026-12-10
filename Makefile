# Reproduction entry points. See README.md. Every long stage first writes a shell
# script to artifacts/experiment-scripts/ and then runs it, so it can be inspected.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON ?= .venv/bin/python
PROFILE ?= full        # setup profile: full, edge or minimal
SEEDS ?= 42            # one seed by default; e.g. SEEDS="42 43 44" adds repeats
ONLY ?=                # regular expression selecting experiment names
PI_HOST ?= raspberry
METER_HOST ?= local
METER_DEVICE ?=
DRY_RUN_EXPERIMENT ?= paper_navir_video

DRIVER = $(PYTHON) scripts/experiments.py
SCRIPT_ARGS = --seeds $(SEEDS) $(if $(ONLY),--only '$(ONLY)',)
SCRIPTS = $(or $(NAVIR_ARTIFACTS),artifacts)/experiment-scripts
PI_ARGS = --host $(PI_HOST) --meter-host $(METER_HOST) $(if $(METER_DEVICE),--meter-device $(METER_DEVICE),) $(if $(ONLY),--only '$(ONLY)',)

.PHONY: help setup data data-grid data-urbansound data-navir record-navir index recipes list \
	train train-missing evaluate evaluate-missing export evaluate-exports evaluate-exports-missing \
	evaluate-host evaluate-host-missing evaluate-chip pi-setup pi-smoke pi-measure pi-measure-missing \
	tables paper dry-run test

help:
	@sed -n 's/^## //p' $(MAKEFILE_LIST)

## Setup
##   setup                 Create .venv (PROFILE=full|edge|minimal)
setup:
	scripts/setup/setup_venv.sh --profile "$(PROFILE)"

## Data
##   data                  Download and preprocess GRID and UrbanSound8K
##   data-navir            Preprocess recorded NAVIR sessions in data/NAVIR
##   record-navir          Record a NAVIR session (RECORDING=name)
##   index                 Build the dataset indexes (needed once, before training)
data: data-grid data-urbansound

data-grid:
	$(PYTHON) data_gen/download_grid.py --data-path data
	$(PYTHON) data_gen/gen_zarr_dataset.py --data-path data
	$(PYTHON) data_gen/make_lip_data.py --data-path data

data-urbansound:
	$(PYTHON) data_gen/download_urbansound8k.py

data-navir:
	$(PYTHON) NAVIR_dataset/gen_zarr_dataset.py --data-path data/NAVIR --navir-root data/NAVIR --zarr-path data/NAVIR_data.zarr
	$(PYTHON) NAVIR_dataset/make_lip_data.py --data-path data/NAVIR --zarr-path data/NAVIR_data.zarr

record-navir:
	@test -n "$(RECORDING)" || { echo 'RECORDING=<name> is required'; exit 2; }
	$(PYTHON) NAVIR_dataset/record_dataset.py --output-dir "data/NAVIR/$(RECORDING)"

index: recipes
	$(PYTHON) scripts/training/train_sentence_pred.py --recipe artifacts/resolved-recipes/paper_grid_unseen_noisy_audio_video.yaml --index-data --seed 42 --calculate-wer
	$(PYTHON) scripts/training/train_sentence_pred.py --recipe artifacts/resolved-recipes/paper_navir_noisy_audio_video.yaml --index-data --seed 42 --calculate-wer

## Experiments (add SEEDS="42 43" for repeats, ONLY=regex to select experiments)
##   list                  List all experiments
##   recipes               Resolve all recipes into artifacts/resolved-recipes
##   train[-missing]       Float, quantized and QAT training of all experiments
##   evaluate[-missing]    WER of every trained stage, all noise conditions
##   export                Build Pi bundles: TFLite exports and Akida conversions
##   evaluate-exports[-missing]  WER of the TFLite exports
##   evaluate-host[-missing]     WER in the Akida software runtime
list:
	@$(DRIVER) list

recipes:
	$(DRIVER) recipes

define stage
	$(DRIVER) script $(1) $(SCRIPT_ARGS) $(2)
	bash $(SCRIPTS)/$(1)$(if $(2),_missing,).sh
endef

train: recipes
	$(call stage,train,)

train-missing: recipes
	$(call stage,train,--missing)

evaluate:
	$(call stage,evaluate,)

evaluate-missing:
	$(call stage,evaluate,--missing)

export:
	$(call stage,export,)

evaluate-exports:
	$(call stage,evaluate-exports,)

evaluate-exports-missing:
	$(call stage,evaluate-exports,--missing)

evaluate-host:
	$(call stage,evaluate-host,)

evaluate-host-missing:
	$(call stage,evaluate-host,--missing)

## Raspberry Pi and AKD1000 (PI_HOST=ssh-host, METER_HOST=local, METER_DEVICE=/dev/hidrawN)
##   pi-setup              Install the Pi environment
##   evaluate-chip         WER with the encoders on the AKD1000 (about 3 h, resumes)
##   pi-smoke              Three iterations of every measurement, no meter
##   pi-measure[-missing]  FNB58 timing and energy of every runtime (about 10.5 min per job)
pi-setup:
	$(PYTHON) scripts/pi/pi_experiments.py setup --host $(PI_HOST) --artifacts artifacts

evaluate-chip:
	$(DRIVER) run evaluate-chip --host $(PI_HOST) $(if $(ONLY),--only '$(ONLY)',)

pi-smoke:
	$(DRIVER) run pi-smoke $(PI_ARGS)

pi-measure:
	$(DRIVER) run pi-measure $(PI_ARGS)

pi-measure-missing:
	$(DRIVER) run pi-measure --missing $(PI_ARGS)

## Paper
##   tables                Rebuild all manuscript tables from saved reports (LATEST=1 for fresh runs)
##   paper                 Build the manuscript PDF
tables:
	$(PYTHON) scripts/paper/build_paper_tables.py $(if $(LATEST),--latest,)

paper:
	$(MAKE) -C paper/access_latex

## Checks
##   dry-run               One-epoch float, quantize, QAT and evaluation of one experiment, in artifacts/dry-run
##   test                  Unit tests
dry-run: export NAVIR_ARTIFACTS = artifacts/dry-run
dry-run: export EXPERIMENT_LOGS = $(abspath artifacts/dry-run/logs)
dry-run:
	rm -rf artifacts/dry-run
	$(DRIVER) recipes
	$(DRIVER) run float --experiment $(DRY_RUN_EXPERIMENT) --epochs 1
	$(DRIVER) run ptq --experiment $(DRY_RUN_EXPERIMENT)
	$(DRIVER) run qat --experiment $(DRY_RUN_EXPERIMENT) --epochs 1
	$(DRIVER) run evaluate --experiment $(DRY_RUN_EXPERIMENT)
	@echo 'Dry run finished; results are in artifacts/dry-run and can be deleted.'

test:
	CUDA_VISIBLE_DEVICES= TF_CPP_MIN_LOG_LEVEL=2 $(PYTHON) -m unittest discover -s tests
