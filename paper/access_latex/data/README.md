# Measurement data behind the manuscript text

These small files hold the measured figures that the manuscript quotes, so the paper can be checked
without the full `artifacts/` tree. The tables in `../generated/` are committed as well, so the PDF
builds from this folder alone.

- `pi_scheduling.json`: whole-system power and energy for per-sentence batching and for inference
  paced at 5 windows per second, with the AKD1000 card installed and removed (Table `tab:pi_paced`
  and the paragraph on batching and fixed-rate operation). Written by
  `scripts/pi/measure_scheduling.py --summarize` from the FNB58 sessions.
- `akd1000_profile/`: where AKD1000 inference time goes, measured on the chip by
  `scripts/pi/profile_akd1000.py profile`, one file per model. `summary.json` is written by
  `scripts/pi/profile_akd1000.py summarize` and gives the reprogramming fit, the reprogramming
  share of NAVIR inference time, the GRID split-encoder cost, co-residence and the merged
  video-encoder and head program.
- `pi_forward.json`: each on-chip component's forward call measured alone, without reprogramming, and
  the estimate of the chip's own forward energy per window (the paragraph on chip-only forward energy).
  Written by `scripts/pi/measure_scheduling.py --summarize-forward` from the FNB58 sessions of
  `--forward`.
