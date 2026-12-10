"""Build every data table of the manuscript from saved evaluation and Pi reports.

Reads only; runs no training, evaluation or measurement. Each table cell comes
from one report on disk. A missing report raises an error unless the table marks
that cell as not applicable, so the paper cannot silently lose a result.

    python scripts/paper/build_paper_tables.py            # the exact runs behind the paper
    python scripts/paper/build_paper_tables.py --latest   # newest runs from `make train`

Selected runs follow the paper's epoch budgets. GRID: 30 float / 15 QAT epochs
for clean-audio models, 100 / 100 for noisy-audio and video models. NAVIR: 200 / 200.
"""
import argparse
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / 'artifacts/evaluation/generated'
PI = ROOT / 'artifacts/benchmarks/pi'
OUTPUT = ROOT / 'paper/access_latex/generated'
CONDITIONS = ('clean', 'snr0', 'snr-5', 'snr-10', 'snr-15')
HEADER = r'Clean & 0 dB & $-5$ dB & $-10$ dB & $-15$ dB'
MODALITIES = (('clean_audio', 'Clean A'), ('noisy_audio', 'Noisy A'), ('video', 'V'),
              ('clean_audio_video', 'Clean AV'), ('noisy_audio_video', 'Noisy AV'))

# split -> modality -> stage -> (evaluation folder under paper/, run timestamp)
# F: float, I: immediate post-training quantization, Q: after QAT.
E100 = 'grid_unseen_extended100'
RUNS = {
    'grid_unseen': {
        'clean_audio': {'F': ('grid_unseen/clean_audio', '2026-09-30_19-18-48'),
                        'I': ('grid_unseen/clean_audio', '2026-10-18_02-20-45'),
                        'Q': ('grid_unseen/clean_audio_qat', '2026-10-19_04-05-21')},
        'noisy_audio': {'F': (f'{E100}/noisy_audio', '2026-10-27_07-37-07'),
                        'I': (f'{E100}/noisy_audio', '2026-10-28_03-06-32'),
                        'Q': (f'{E100}/noisy_audio_qat', '2026-10-28_14-17-24')},
        'video': {'F': (f'{E100}/video', '2026-10-27_21-42-01'),
                  'I': (f'{E100}/video', '2026-10-28_03-09-21'),
                  'Q': (f'{E100}/video_qat', '2026-10-29_17-03-27')},
        'clean_audio_video': {'F': ('grid_unseen/clean_audio_video', '2026-09-30_20-59-44'),
                              'I': ('grid_unseen/clean_audio_video', '2026-10-18_02-21-57'),
                              'Q': ('grid_unseen/clean_audio_video_qat', '2026-10-19_04-49-43')},
        'noisy_audio_video': {'F': (f'{E100}/noisy_audio_video', '2026-10-27_15-24-29'),
                              'I': (f'{E100}/noisy_audio_video', '2026-10-28_03-07-49'),
                              'Q': (f'{E100}/noisy_audio_video_qat', '2026-10-28_22-02-55')}},
    'grid_overlap': {
        'clean_audio': {'F': ('grid_overlap/clean_audio', '2026-09-29_03-33-10'),
                        'I': ('grid_overlap/clean_audio', '2026-10-18_02-14-05'),
                        'Q': ('grid_overlap/clean_audio_qat', '2026-10-18_02-44-24')},
        'noisy_audio': {'F': ('grid_overlap/noisy_audio', '2026-09-29_17-24-08'),
                        'I': ('grid_overlap/noisy_audio', '2026-10-18_02-16-47'),
                        'Q': ('grid_overlap/noisy_audio_qat', '2026-10-18_18-08-06')},
        'video': {'F': ('grid_overlap/video', '2026-09-30_12-16-13'),
                  'I': ('grid_overlap/video', '2026-10-18_02-19-29'),
                  'Q': ('grid_overlap/video_qat', '2026-10-28_03-10-43')},
        'clean_audio_video': {'F': ('grid_overlap/clean_audio_video', '2026-09-29_09-08-26'),
                              'I': ('grid_overlap/clean_audio_video', '2026-11-03_20-47-36'),
                              'Q': ('grid_overlap/clean_audio_video_qat', '2026-11-03_21-19-54')},
        'noisy_audio_video': {'F': ('grid_overlap/noisy_audio_video', '2026-09-29_23-17-46'),
                              'I': ('grid_overlap/noisy_audio_video', '2026-10-18_02-18-00'),
                              'Q': ('grid_overlap/noisy_audio_video_qat', '2026-10-06_16-58-54')}},
    'navir': {
        'clean_audio': {'F': ('navir/clean_audio', '2026-10-13_03-50-04'),
                        'I': ('navir/clean_audio', '2026-10-18_02-27-19'),
                        'Q': ('navir/clean_audio_qat', '2026-10-19_13-20-53')},
        'noisy_audio': {'F': ('navir/noisy_audio', '2026-10-13_15-38-18'),
                        'I': ('navir/noisy_audio', '2026-10-18_02-28-20'),
                        'Q': ('navir/noisy_audio_qat', '2026-10-19_18-26-43')},
        'video': {'F': ('navir/video', '2026-10-14_05-24-21'),
                  'I': ('navir/video', '2026-10-18_02-31-49'),
                  'Q': ('navir/video_qat', '2026-10-20_13-12-30')},
        'clean_audio_video': {'F': ('navir/clean_audio_video', '2026-10-13_04-19-13'),
                              'I': ('navir/clean_audio_video', '2026-10-18_02-27-42'),
                              'Q': ('navir/clean_audio_video_qat', '2026-10-19_14-16-11')},
        'noisy_audio_video': {'F': ('navir/noisy_audio_video', '2026-10-13_16-12-06'),
                              'I': ('navir/noisy_audio_video', '2026-10-18_02-28-44'),
                              'Q': ('navir/noisy_audio_video_qat', '2026-10-19_19-25-22')}},
    'navir_unseen': {
        'clean_audio': {'F': ('navir_unseen/clean_audio', '2026-10-13_18-11-38'),
                        'I': ('navir_unseen/clean_audio', '2026-10-18_02-29-22'),
                        'Q': ('navir_unseen/clean_audio_qat', '2026-10-19_23-36-44')},
        'noisy_audio': {'F': ('navir_unseen/noisy_audio', '2026-10-13_20-35-41'),
                        'I': ('navir_unseen/noisy_audio', '2026-10-18_02-30-23'),
                        'Q': ('navir_unseen/noisy_audio_qat', '2026-10-20_04-39-40')},
        'video': {'F': ('navir_unseen/video', '2026-10-14_03-41-12'),
                  'I': ('navir_unseen/video', '2026-10-18_02-31-25'),
                  'Q': ('navir_unseen/video_qat', '2026-10-20_09-43-40')},
        'clean_audio_video': {'F': ('navir_unseen/clean_audio_video', '2026-10-13_18-40-05'),
                              'I': ('navir_unseen/clean_audio_video', '2026-10-18_02-29-46'),
                              'Q': ('navir_unseen/clean_audio_video_qat', '2026-10-20_00-31-19')},
        'noisy_audio_video': {'F': ('navir_unseen/noisy_audio_video', '2026-10-13_21-09-12'),
                              'I': ('navir_unseen/noisy_audio_video', '2026-10-18_02-30-47'),
                              'Q': ('navir_unseen/noisy_audio_video_qat', '2026-10-20_05-36-13')}},
}
FOLDS = {'01': ('paper/navir_cv/fold_01/noisy_audio_video', '2026-10-13_06-09-36'),
         '02': ('paper/navir_cv/fold_02/noisy_audio_video', '2026-10-13_08-03-11'),
         '03': ('paper/navir_cv/fold_03/noisy_audio_video', '2026-10-31_02-35-35'),
         '04': ('paper/navir_cv/fold_04/noisy_audio_video', '2026-10-13_11-50-35'),
         '05': ('paper/navir_unseen/noisy_audio_video', '2026-10-13_21-09-12'),
         '06': ('paper/navir_cv/fold_06/noisy_audio_video', '2026-10-13_13-44-03')}
COMPETITORS = {'grid_unseen': ('resubmission/competitor/grid_unseen/av', 'resubmission/mobilenet_video'),
               'grid_overlap': ('resubmission/competitor/grid_overlap/av', 'resubmission/mobilenet_overlap_video'),
               'navir': ('resubmission/competitor/navir_overlap/av', 'resubmission/competitor/navir_overlap/video'),
               'navir_unseen': ('resubmission/competitor/navir_unseen_fold_05/av',
                                'resubmission/competitor/navir_unseen_fold_05/video')}
SPLIT_NAMES = {'grid_unseen': 'GRID unseen', 'grid_overlap': 'GRID overlap',
               'navir': 'NAVIR overlap', 'navir_unseen': 'NAVIR speaker 05'}
# The 30-epoch panel the software ablations share (includes their concat. and 15/5 baselines).
ABLATION_AV = 'paper/grid_unseen/noisy_audio_video'
ABLATION_V = 'paper/grid_unseen/video'
OLD_V_RUN = '2026-10-01_06-37-52'
OLD_AV_RUN = '2026-10-01_02-39-03'
REAL_UNITS = '__real_units_v1__20261102T164301Z_645dd4fa'
# name, dataset, split, TFLite/Keras label, QAT label, converted-runtime label,
# condition, modality key, folder under converted/.
MODULAR = (
    ('NC V', 'GRID unseen', 'grid_unseen', 'paper_grid_unseen_video_s42_clean_tflite_neural',
     'paper_grid_unseen_e100_video_qat_s42_clean_neural', 'paper_grid_unseen_e100_video_qat_s42_clean_components',
     'clean', 'video', 'paper_grid_unseen_e100_video'),
    ('NC AV', 'GRID unseen', 'grid_unseen', 'paper_grid_unseen_e100_noisy_audio_video_s42_snr-10_tflite_neural',
     'paper_grid_unseen_e100_noisy_audio_video_qat_s42_snr-10_neural',
     'paper_grid_unseen_e100_noisy_audio_video_qat_s42_snr-10_components',
     'snr-10', 'noisy_audio_video', 'paper_grid_unseen_e100_noisy_audio_video'),
    ('NC V', 'NAVIR overlap', 'navir', 'paper_navir_video_s42_clean_tflite_neural',
     'paper_navir_video_qat_s42_clean_neural', 'paper_navir_video_qat_s42_clean_components' + REAL_UNITS,
     'clean', 'video', 'paper_navir_video'),
    ('NC AV', 'NAVIR overlap', 'navir', 'paper_navir_noisy_audio_video_s42_snr-10_tflite_neural',
     'paper_navir_noisy_audio_video_qat_s42_snr-10_neural',
     'paper_navir_noisy_audio_video_qat_s42_snr-10_components' + REAL_UNITS,
     'snr-10', 'noisy_audio_video', 'paper_navir_noisy_audio_video'),
)
# name, dataset, label, condition, Keras float evaluation folder
CONVENTIONAL = (
    ('MobileNet V', 'GRID unseen', 'ann_competitor_grid_unseen_video_s42_clean_neural', 'clean',
     'resubmission/mobilenet_video'),
    ('MobileNet AV', 'GRID unseen', 'ann_competitor_grid_unseen_av_s42_snr-10_neural', 'snr-10',
     'resubmission/competitor/grid_unseen/av'),
    ('ShuffleNet V', 'GRID unseen', 'ann_shufflenet_video_s42_clean_neural', 'clean', 'resubmission/shufflenet_video'),
    ('MobileNet V', 'NAVIR overlap', 'ann_competitor_navir_overlap_video_s42_clean_neural', 'clean',
     'resubmission/competitor/navir_overlap/video'),
    ('MobileNet AV', 'NAVIR overlap', 'ann_competitor_navir_overlap_av_s42_snr-10_neural', 'snr-10',
     'resubmission/competitor/navir_overlap/av'),
)
RUNTIME_NAMES = {'fp32': 'TFLite FP32', 'int8': 'TFLite INT8$^{*}$', 'keras': 'Keras FP32', 'qat': 'Keras QAT',
                 'host-snn': 'Host SNN', 'akida': 'AKD1000'}


# Folders of the pinned runs mapped to those written by scripts/experiments.py.
LATEST_FOLDERS = {
    'resubmission/akida_av_sum': 'ablation/fusion_sum', 'resubmission/akida_av_gated': 'ablation/fusion_gated',
    'resubmission/akida_window12_overlap7': 'ablation/window_12_5', 'resubmission/akida_window18_overlap13': 'ablation/window_18_5',
    'resubmission/akida_window15_overlap5': 'ablation/window_15_10', 'resubmission/akida_window15_overlap13': 'ablation/window_15_2',
    'resubmission/akida_audio_window48': 'ablation/audio_48', 'resubmission/akida_audio_window60': 'ablation/audio_60',
    'resubmission/akida_audio_window72': 'ablation/audio_72', ABLATION_AV: 'ablation/baseline_av', ABLATION_V: 'ablation/baseline_video',
    'resubmission/competitor/grid_unseen/av': 'conventional/grid_unseen/av', 'resubmission/mobilenet_video': 'conventional/grid_unseen/video',
    'resubmission/competitor/grid_overlap/av': 'conventional/grid_overlap/av', 'resubmission/mobilenet_overlap_video': 'conventional/grid_overlap/video',
    'resubmission/competitor/navir_overlap/av': 'conventional/navir_overlap/av', 'resubmission/competitor/navir_overlap/video': 'conventional/navir_overlap/video',
    'resubmission/competitor/navir_unseen_fold_05/av': 'conventional/navir_unseen_fold_05/av',
    'resubmission/competitor/navir_unseen_fold_05/video': 'conventional/navir_unseen_fold_05/video',
    'resubmission/shufflenet_video': 'conventional/shufflenet/video',
}
LATEST = False


def latest_label(label):
    """Pi bundle label of a pinned run as written by scripts/experiments.py (seed 42)."""
    names = {'ann_competitor_grid_unseen_video': 'ann_grid_unseen_video', 'ann_competitor_grid_unseen_av': 'ann_grid_unseen_av',
             'ann_shufflenet_video': 'ann_shufflenet_video', 'ann_competitor_navir_overlap_video': 'ann_navir_overlap_video',
             'ann_competitor_navir_overlap_av': 'ann_navir_overlap_av', 'paper_grid_unseen_e100_video': 'paper_grid_unseen_video',
             'paper_grid_unseen_e100_noisy_audio_video': 'paper_grid_unseen_noisy_audio_video',
             'paper_grid_unseen_e100_noisy_audio': 'paper_grid_unseen_noisy_audio', 'paper_grid_unseen_noisy_audio_video': 'paper_grid_unseen_noisy_audio_video',
             'paper_grid_unseen_video': 'paper_grid_unseen_video', 'paper_navir_video': 'paper_navir_video',
             'paper_navir_noisy_audio_video': 'paper_navir_noisy_audio_video'}
    match = re.match(r'(.+?)(?:_qat)?_s42(?:_(clean|snr-10))?(?:_tflite)?(?:_neural|_components)?(?:__real_units.*)?$', label)
    if not match or match.group(1) not in names:
        raise ValueError(f'Unknown label {label}')
    name = names[match.group(1)]
    condition = match.group(2) or ('clean' if 'video' in name and 'audio' not in name else 'snr-10')
    kind = 'components' if 'components' in label else 'neural' if '_qat_' in label else 'tflite'
    return f'{name}_s42_{condition}_{kind}'


def load(path):
    return json.loads(Path(path).read_text())


def reports(folder, run, stage, condition):
    """Saved reports for one run/stage/condition (noisy -10 dB uses matched_decoders)."""
    pattern = f'*__{stage}__{condition}__*.json'
    if LATEST:
        folder = LATEST_FOLDERS.get(folder, folder.replace('grid_unseen_extended100', 'grid_unseen'))
        run = None
    directories = sorted((EVALUATION / folder).glob(f'{run}*')) if run else sorted((EVALUATION / folder).glob('*'))
    found = [path for directory in directories for path in directory.glob(pattern)
             if not path.stem.endswith('_predictions')]
    if not found:
        raise FileNotFoundError(f'{folder} {run} {stage} {condition}')
    if LATEST:
        return load(found[-1])  # newest run; run directories sort by timestamp
    if len(found) > 1:
        raise ValueError(f'Ambiguous reports: {found}')
    return load(found[0])


def stage_report(split, modality, stage, condition):
    folder, run = RUNS[split][modality][stage]
    return reports('paper/' + folder, run, 'float' if stage == 'F' else 'quantized', condition)


def wer(report, decoder='grammar'):
    return 100 * report['decoders'][decoder]['wer']


def cell(function, *arguments):
    return f'{function(*arguments):.2f}'


def has_audio(modality):
    return modality != 'video'


def stage_row(label, split, modality, stage):
    values = []
    for condition in CONDITIONS:
        if condition != 'clean' and not has_audio(modality):
            values.append('---')
        else:
            values.append(f"{wer(stage_report(split, modality, stage, condition)):.2f}")
    return f'{label} & ' + ' & '.join(values) + r' \\'


def bold_best(values, fmt='{:.2f}', lower=True):
    """Format numbers and bold the best one, ties included at printed precision; None prints as ---."""
    texts = [None if value is None else fmt.format(value) for value in values]
    numbers = [float(text) for text in texts if text is not None]
    target = (min if lower else max)(numbers) if len(numbers) > 1 else None
    return ['---' if text is None else rf'\textbf{{{text}}}' if float(text) == target else text for text in texts]


def bold_columns(matrix, fmt='{:.2f}', lower=True):
    """bold_best down each column of a list of rows."""
    columns = [bold_best(column, fmt, lower) for column in zip(*matrix)]
    return [list(row) for row in zip(*columns)]


def latex_table(caption, label, heading, rows, columns, star=False, size='footnotesize', spacing=3):
    environment = 'table*' if star else 'table'
    body = '\n'.join(rows)
    return (f'\\begin{{{environment}}}[t]\n\\centering\n\\{size}\n\\setlength{{\\tabcolsep}}{{{spacing}pt}}\n'
            f'\\caption{{{caption}}}\n\\label{{{label}}}\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n'
            f'{heading} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{{environment}}}\n')


def main_recognition():
    tables = []
    titles = {
        'grid_unseen': ('GRID unseen-speaker', 'tab:grid_unseen'),
        'grid_overlap': ('GRID overlapped-speaker', 'tab:grid_overlap'),
        'navir': ('six-speaker NAVIR sentence-group overlap', 'tab:navir_overlap'),
        'navir_unseen': ('NAVIR held-out speaker 05', 'tab:navir_speaker05'),
    }
    for split, (title, label) in titles.items():
        values = [[wer(stage_report(split, modality, 'Q', condition))
                   if condition == 'clean' or has_audio(modality) else None for condition in CONDITIONS]
                  for modality, _ in MODALITIES]
        rows = [f'{name} & ' + ' & '.join(cells) + r' \\'
                for (_, name), cells in zip(MODALITIES, bold_columns(values))]
        tables.append(latex_table(
            f'WER (\\%) on {title} after QAT, with grammar-constrained decoding. Rows give the training '
            'modalities and columns the test condition. Audio conditions do not apply to V. Bold marks the lowest '
            'WER in each column.',
            label, f'Training & {HEADER}', rows, '@{}lccccc@{}'))
    return tables


def fold_tables():
    wers, semantics = {}, {}
    for fold, (folder, run) in FOLDS.items():
        wers[fold], semantics[fold] = [], []
        for condition in CONDITIONS:
            report = reports(folder, run, 'float', condition)
            wers[fold].append(wer(report))
            semantics[fold].append(100 * report['decoders']['grammar']['command_accuracy'])

    def rows(values, deviation):
        lines = [f'{fold} & ' + ' & '.join(f'{v:.2f}' for v in values[fold]) + r' \\' for fold in FOLDS]
        columns = list(zip(*values.values()))
        lines.append('Mean & ' + ' & '.join(f'{statistics.mean(c):.2f}' for c in columns) + r' \\')
        if deviation:
            lines.append('SD & ' + ' & '.join(f'{statistics.stdev(c):.2f}' for c in columns) + r' \\')
        return lines

    wer_table = latex_table(
        'Leave-one-speaker-out float noisy-AV WER (\\%) on NAVIR with grammar-constrained decoding. Each fold '
        'trains on five speakers. SD is between speakers.',
        'tab:navir_folds', f'Held-out speaker & {HEADER}', rows(wers, True), '@{}lccccc@{}')
    semantic_table = latex_table(
        'Leave-one-speaker-out float noisy-AV command accuracy (\\%) on NAVIR, from the same evaluations as '
        'Table~\\ref{tab:navir_folds}. A command is correct when its action, object and location all match.',
        'tab:navir_semantic', f'Held-out speaker & {HEADER}', rows(semantics, False), '@{}lccccc@{}')
    return wer_table, semantic_table


def competitor_table():
    rows = []
    for index, (split, (audio_visual, video)) in enumerate(COMPETITORS.items()):
        if index:
            rows.append(r'\midrule')
        name = SPLIT_NAMES[split]
        modular, conventional = bold_columns([
            [wer(stage_report(split, 'noisy_audio_video', 'F', condition)) for condition in CONDITIONS],
            [wer(reports(audio_visual, None, 'float', condition)) for condition in CONDITIONS]])
        rows.append(f'{name}, NC AV & ' + ' & '.join(modular) + r' \\')
        rows.append(f'{name}, conventional AV & ' + ' & '.join(conventional) + r' \\')
        blanks = ' & '.join(['---'] * 4)
        nc_video, conventional_video = bold_best([wer(stage_report(split, 'video', 'F', 'clean')),
                                                  wer(reports(video, None, 'float', 'clean'))])
        rows.append(f"{name}, NC V & {nc_video} & {blanks} \\\\")
        rows.append(f"{name}, conventional V & {conventional_video} & {blanks} \\\\")
    return latex_table(
        'Float WER (\\%) of the neuromorphic-compatible (NC) models and the conventional baselines on identical test inputs, with the '
        'same grammar decoder. Conventional AV combines MobileNetV2-TCN video with BC-ResNet-3 audio. Conventional '
        'V omits the audio branch. Conventional models train for 60 epochs on GRID and 200 on NAVIR. Bold marks the lower WER of each NC and '
        'conventional pair.',
        'tab:competitors', f'Model & {HEADER}', rows, '@{}lccccc@{}', star=True)


def quantization_table():
    rows = []
    for index, split in enumerate(RUNS):
        if index:
            rows.append(r'\midrule')
        for modality, name in (('noisy_audio_video', 'Noisy AV'), ('noisy_audio', 'Noisy A'), ('video', 'V')):
            for stage, stage_name in (('F', 'float'), ('I', 'quantized'), ('Q', 'QAT')):
                rows.append(stage_row(f'{SPLIT_NAMES[split]}, {name}, {stage_name}', split, modality, stage))
    return latex_table(
        'WER (\\%) at each quantization stage with grammar-constrained decoding: float, immediately after '
        'quantization, and after QAT. Clean-audio training behaves similarly and is omitted.',
        'tab:quantization', f'Model and stage & {HEADER}', rows, '@{}lccccc@{}', star=True)


def decoder_table():
    panel = (('grid_unseen', 'GRID unseen'), ('grid_overlap', 'GRID overlap'), ('navir', 'NAVIR overlap'),
             ('navir_unseen', 'NAVIR speaker 05'))
    rows = []
    for index, (split, name) in enumerate(panel):
        if index:
            rows.append(r'\midrule')
        for modality, modality_name in (('noisy_audio', 'A'), ('noisy_audio_video', 'AV')):
            report = stage_report(split, modality, 'Q', 'snr-10')
            decoders = (('greedy', 'Greedy'), ('beam', 'Prefix beam'), ('grammar', 'Grammar'))
            values = [report['decoders'][decoder] for decoder, _ in decoders]
            percent = lambda key: [None if v.get(key) is None else 100 * v[key] for v in values]
            columns = zip(bold_best(percent('wer')), bold_best(percent('sentence_accuracy'), lower=False),
                          bold_best(percent('command_accuracy'), lower=False))
            for (_, decoder_name), (error, sentence, command) in zip(decoders, columns):
                rows.append(f"{name} {modality_name} & {decoder_name} & {error} & {sentence} & {command} \\\\")
    return latex_table(
        'Effect of the decoder on identical post-QAT logits at $-10$ dB. All decoders use the same model outputs. '
        'Prefix beam is unconstrained, and grammar restricts outputs to valid sentences. Sent.: exact sentence accuracy. Cmd.: command accuracy. Bold marks the best decoder for each model.',
        'tab:decoders', r'Model & Decoder & WER (\%) & Sent. (\%) & Cmd. (\%)', rows, '@{}llccc@{}')


def converted(folder):
    return folder.replace('_e100', '') if LATEST else folder


def tflite_wer(label, precision, condition):
    label = latest_label(label) if LATEST else label
    return wer(load(EVALUATION / f'tflite/pi/{label}/model_{precision}/{condition}__matched_decoders.json'))


def export_table():
    panel = [(name, dataset, label, condition) for name, dataset, _split, label, _q, _c, condition, _m, _f in MODULAR]
    panel += [(name, dataset, label, condition) for name, dataset, label, condition, _ in CONVENTIONAL
              if not name.startswith('Shuffle')]
    panel.append(('NC A', 'GRID unseen', 'paper_grid_unseen_e100_noisy_audio_s42_snr-10_tflite_neural', 'snr-10'))
    rows = []
    for name, dataset, label, condition in sorted(panel, key=lambda item: (item[1], item[0])):
        rows.append(f'{dataset} {name} & {tflite_wer(label, "fp32", condition):.2f} & '
                    f'{tflite_wer(label, "int8", condition):.2f} \\\\')
    return latex_table(
        'WER (\\%) of TFLite exports of the float checkpoints with grammar-constrained decoding, at $-10$ dB for '
        'models with audio and on clean inputs for V. INT8 denotes INT8 external tensors. These graphs keep some '
        'floating-point operators.',
        'tab:exports', 'Exported model & FP32 & INT8', rows, '@{}lcc@{}')


def akida_table():
    rows = []
    for index, (name, dataset, split, _l, _q, _c, _cond, modality, folder) in enumerate(MODULAR):
        if index:
            rows.append(r'\midrule')
        conditions = CONDITIONS if has_audio(modality) else ('clean',)
        for runtime, values in (
                ('Keras QAT', [wer(stage_report(split, modality, 'Q', c)) for c in conditions]),
                ('Host SNN', [wer(load(EVALUATION / 'converted' / converted(folder) / c / 'report.json')) for c in conditions]),
                ('AKD1000', [wer(load(EVALUATION / 'converted' / converted(folder) / f'{c}_akd1000' / 'report.json')) for c in conditions])):
            cells = [f'{v:.2f}' for v in values] + ['---'] * (5 - len(values))
            rows.append(f'{dataset} {name}, {runtime} & ' + ' & '.join(cells) + r' \\')
    return latex_table(
        'WER (\\%) over the full test partitions in the deployed runtimes, with grammar-constrained decoding. '
        'Host SNN is the Akida software runtime. In the AKD1000 rows every encoder runs on the chip.',
        'tab:akida_wer', f'Model and runtime & {HEADER}', rows, '@{}lccccc@{}', star=True)


def pi_acquisitions():
    """Valid sessions per (label, backend, threads, mode), most recent first."""
    groups = {}
    for path in PI.glob('*.meter.json'):
        benchmark_path = path.with_name(path.name.replace('.meter.json', '.json'))
        if not benchmark_path.exists():
            continue
        meter = load(path)
        if meter.get('state') != 'completed':
            continue
        inference, idle = meter['inference'], meter['idle']
        pi_seconds = inference['pi_end']['perf_counter'] - inference['pi_start']['perf_counter']
        # Screen sessions whose host energy interval disagrees with the Pi count interval.
        if abs(inference['duration_seconds'] - pi_seconds) > 1.0 or inference['duration_seconds'] < 299:
            continue
        benchmark = load(benchmark_path)
        match = re.match(r'(.+?)__(fp32|int8|keras|qat|host-snn|akida)__window__t(\d+)__', path.name)
        if not match:
            continue
        label, backend, threads = match.group(1), match.group(2), int(match.group(3))
        report = benchmark.get('execution_report') or {}
        count = inference['completed_invocations']
        entry = {'start': inference['host_start']['unix_seconds'],
                 'frequency': 1000 / benchmark['latency_ms_mean'],
                 'total': inference['integrated_joules'] / count / 3.6,
                 'incremental': (inference['integrated_joules']
                                 - idle['mean_power_watts'] * inference['duration_seconds']) / count / 3.6,
                 'mode': report.get('mode')}
        groups.setdefault((label, backend, threads), []).append(entry)
    return groups


def pi_row(groups, label, backend, threads):
    entries = groups[(latest_label(label) if LATEST else label, backend, threads)]
    if backend == 'qat':  # Only graph-forward sessions; eager QAT is not the deployed execution.
        entries = [entry for entry in entries if str(entry['mode']).startswith('graph')]
    return max(entries, key=lambda entry: entry['start'])


def pi_wer(backend, label, condition, split=None, modality=None, folder=None, keras=None):
    if backend in ('fp32', 'int8'):
        return tflite_wer(label, backend, condition)
    if backend == 'keras':
        if keras:
            return wer(reports(keras, None, 'float', condition))
        return wer(stage_report(split, modality, 'F', condition))
    if backend == 'qat':
        return wer(stage_report(split, modality, 'Q', condition))
    if backend == 'host-snn':
        return wer(load(EVALUATION / 'converted' / converted(folder) / condition / 'report.json'))
    return wer(load(EVALUATION / 'converted' / converted(folder) / f'{condition}_akd1000' / 'report.json'))


def pi_tables():
    groups = pi_acquisitions()
    main, threads = [], []
    previous = None
    for name, dataset, label, condition, keras in CONVENTIONAL:
        if name.startswith('Mobile'):
            entry = pi_row(groups, label, 'int8', 4)
            line = (dataset, name, RUNTIME_NAMES['int8'], pi_wer('int8', label, condition), entry)
            main.append(line)
    for name, dataset, split, tflite, qat, component, condition, modality, folder in MODULAR:
        for backend, label in (('int8', tflite), ('qat', qat), ('host-snn', component), ('akida', component)):
            entry = pi_row(groups, label, backend, 4)
            value = pi_wer(backend, label, condition, split, modality, folder)
            main.append((dataset, name, RUNTIME_NAMES[backend], value, entry))
    main.sort(key=lambda item: (item[0], not item[1].startswith('Mobile'), item[1]))
    # Bold the best throughput and energy among the runtimes of each dataset and modality.
    marks = {}
    for group in {(dataset, name.split()[-1]) for dataset, name, *_ in main}:
        members = [index for index, (dataset, name, *_) in enumerate(main) if (dataset, name.split()[-1]) == group]
        entries = [main[index][4] for index in members]
        columns = (bold_best([e['frequency'] for e in entries], lower=False),
                   bold_best([1000 * e['total'] for e in entries], '{:.1f}'),
                   bold_best([1000 * e['incremental'] for e in entries], '{:.1f}'))
        marks.update({index: cells for index, cells in zip(members, zip(*columns))})
    lines = []
    for index, (dataset, name, runtime, value, entry) in enumerate(main):
        if previous and previous != dataset:
            lines.append(r'\midrule')
        previous = dataset
        frequency, total, incremental = marks[index]
        lines.append(f"{dataset} & {name} & {runtime} & {value:.2f} & {frequency} & {total} & {incremental} \\\\")
    main_table = latex_table(
        'Sustained Raspberry Pi 5 measurements with four threads and one neural-window inference per iteration. '
        'V uses clean inputs and AV uses $-10$ dB. Total energy is whole-system supply energy per inference. Incremental energy '
        'subtracts the session idle power. WER is measured over the full test partition in the same runtime. '
        'Bold marks the highest frequency and lowest energy among the runtimes of each dataset and modality. '
        '$^{*}$INT8 external tensors with some floating-point operators.',
        'tab:pi_energy', r'Dataset & Model & Runtime & WER (\%) & Freq. (it/s) & Total $\mu$Wh & Incr. $\mu$Wh',
        lines, '@{}llllrrr@{}', star=True, size='scriptsize')

    previous = None
    rows = []
    panel = [(name, dataset, [('fp32', label), ('int8', label), ('keras', label)], condition,
              dict(keras=keras)) for name, dataset, label, condition, keras in CONVENTIONAL]
    panel += [(name, dataset, [('fp32', tflite), ('int8', tflite), ('keras', tflite), ('qat', qat)], condition,
               dict(split=split, modality=modality))
              for name, dataset, split, tflite, qat, _c, condition, modality, _f in MODULAR]
    for name, dataset, runtimes, condition, extra in sorted(panel, key=lambda item: (item[1], item[0])):
        if previous and previous != dataset:
            rows.append(r'\midrule')
        previous = dataset
        for backend, label in runtimes:
            one, four = pi_row(groups, label, backend, 1), pi_row(groups, label, backend, 4)
            value = pi_wer(backend, label, condition, **extra)
            one_rate, four_rate = bold_best([one['frequency'], four['frequency']], lower=False)
            one_energy, four_energy = bold_best([1000 * one['total'], 1000 * four['total']], '{:.1f}')
            rows.append(f"{dataset} {name} & {RUNTIME_NAMES[backend]} & {value:.2f} & {one_rate} & "
                        f"{one_energy} & {four_rate} & {four_energy} \\\\")
    thread_table = latex_table(
        'CPU runtimes on the Raspberry Pi 5 with one and four threads: frequency (it/s) and total energy per '
        'inference ($\\mu$Wh). V uses clean inputs and AV uses $-10$ dB. Keras QAT runs in graph mode and Keras FP32 eagerly. '
        'Bold marks the better thread count for each runtime. '
        '$^{*}$INT8 external tensors with some floating-point operators.',
        'tab:pi_threads', r'Model & Runtime & WER (\%) & it/s, 1T & $\mu$Wh, 1T & it/s, 4T & $\mu$Wh, 4T',
        rows, '@{}llrrrrr@{}', star=True, size='scriptsize')
    return main_table, thread_table


def ablation_tables():
    fusion = []
    for name, parameters, folder, run in (('Concat.', '2.883', ABLATION_AV, OLD_AV_RUN),
                                          ('Sum', '2.817', 'resubmission/akida_av_sum', None),
                                          ('Gated', '2.949', 'resubmission/akida_av_gated', None)):
        fusion.append((name, parameters, [wer(reports(folder, run, 'float', c)) for c in CONDITIONS]))
    fusion = [f'{name} & {parameters} & ' + ' & '.join(cells) + r' \\'
              for (name, parameters, _), cells in zip(fusion, bold_columns([values for *_, values in fusion]))]
    fusion_table = latex_table(
        'Fusion ablation on GRID unseen: float noisy-AV WER (\\%), 30 training epochs. Sum and gated fusion first '
        'project each modality to 256 dimensions. Bold marks the lowest WER in each column.',
        'tab:ablation_fusion', r'Fusion & M params & Clean & 0 dB & $-5$ & $-10$ & $-15$', fusion, '@{}lcccccc@{}')

    windows = []
    for label, count, folder, run in (('12 / 5', 13, 'resubmission/akida_window12_overlap7', None),
                                      ('15 / 5 (base)', 13, ABLATION_V, OLD_V_RUN),
                                      ('18 / 5', 12, 'resubmission/akida_window18_overlap13', None),
                                      ('15 / 10', 7, 'resubmission/akida_window15_overlap5', None),
                                      ('15 / 2', 31, 'resubmission/akida_window15_overlap13', None)):
        windows.append((label, count, count * int(label.split('/')[0]), wer(reports(folder, run, 'float', 'clean'))))
    windows = [f'{label} & {count} & {frames} & {cell} \\\\'
               for (label, count, frames, _), cell in zip(windows, bold_best([row[3] for row in windows]))]
    window_table = latex_table(
        'Visual window ablation on GRID unseen: float V WER (\\%) on clean inputs, 30 training epochs. $W/S$ is the '
        'window width and stride in frames, $T$ the output windows per recording and $TW$ the frames encoded per '
        'recording. Bold marks the lowest WER.',
        'tab:ablation_windows', r'$W/S$ & $T$ & $TW$ & WER', windows, '@{}lccc@{}')

    context = []
    widths = (48, 60, 72)
    values = [[wer(reports(f'resubmission/akida_audio_window{bins}', None, 'float', c)) for c in CONDITIONS]
              for bins in widths]
    for bins, cells in zip(widths, bold_columns(values)):
        context.append(f'{bins} & ' + ' & '.join(cells) + r' \\')
    context_table = latex_table(
        'Audio context ablation on GRID unseen: float noisy-A WER (\\%), 30 training epochs, by context width in mel '
        'time bins. All variants share one window-centre grid and produce 13 outputs per recording. Bold marks the '
        'lowest WER in each column.',
        'tab:ablation_context', r'Bins & Clean & 0 dB & $-5$ & $-10$ & $-15$', context, '@{}lccccc@{}')
    return fusion_table, window_table, context_table


def mapping_table():
    rows = []
    for name, dataset, _split, _l, _q, component, _cond, modality, _f in MODULAR:
        component = latest_label(component) if LATEST else component
        logs = sorted(PI.glob(f'{component}__akida__window__t4__*.log'))
        text = logs[-1].read_text(errors='replace')
        for title, component_name in (('IMAGE ENCODER', 'Image'), ('VIDEO ENCODER', 'Video'),
                                      ('SPEC ENCODER', 'Spec'), ('PREDICTOR', 'Head')):
            section = re.search(rf'{title} SUMMARY:(.*?){title} SEQUENCES', text, re.DOTALL)
            if not section:
                if title == 'PREDICTOR':
                    rows.append(f'{dataset} {name} & {component_name} & CPU (Keras QAT) & --- & --- \\\\')
                continue
            summary = re.search(r'\[[\d, ]+\]\s+\[[\d, ]+\]\s+(\d+)\s+(\d+)\s+(\d+)', section.group(1))
            software = re.findall(r'SW/(\S+) \(Software\)', section.group(1))
            where = 'AKD1000' + (' + CPU (' + ', '.join(s.replace('_', r'\_') for s in software) + ')' if software else '')
            rows.append(f'{dataset} {name} & {component_name} & {where} & {summary.group(1)} & {summary.group(3)} \\\\')
    return latex_table(
        'Deployed mapping of each component, from the measured sessions. NPs are the neural processors reported by '
        'the Akida SDK.',
        'tab:akida_mapping', 'Model & Component & Execution & Sequences & NPs', rows, '@{}lllcc@{}', star=True)


# Written by scripts/pi/measure_scheduling.py --summarize; committed, so this table needs no artifacts.
SCHEDULING = ROOT / 'paper/access_latex/data/pi_scheduling.json'
SCHEDULED_MODELS = (('GRID V', 'grid_v'), ('GRID AV', 'grid_av'), ('NAVIR V', 'navir_v'), ('NAVIR AV', 'navir_av'))


def scheduling_table(rate=5.0):
    """Whole-system power at a fixed window rate, with the AKD1000 card installed and removed."""
    summary = load(SCHEDULING)

    def power(setup, model, runtime, scope):
        matches = [r['active_w'] for r in summary[setup] if (r['model'], r['runtime'], r['scope'],
                   r['target_windows_per_second']) == (model, runtime, scope, rate)]
        if len(matches) != 1:
            raise ValueError(f'Expected one {setup} session for {model} {runtime} {scope} at {rate:g}/s')
        return matches[0]
    installed = (('akida', 'window'), ('akida', 'sentence'), ('nc_tflite', 'window'), ('mobilenet_tflite', 'window'))
    removed = (('nc_tflite', 'window'), ('mobilenet_tflite', 'window'))
    rows = [f'{name} & ' + ' & '.join(bold_best([power('card_installed', model, *k) for k in installed])
                                      + bold_best([power('card_removed', model, *k) for k in removed])) + r' \\'
            for name, model in SCHEDULED_MODELS]

    def idle(setup):
        values = [r['idle_w'] for r in summary[setup]]
        return f'{min(values):.2f}--{max(values):.2f}'
    heading = (r' & \multicolumn{4}{c}{Card installed} & \multicolumn{2}{c}{Card removed} \\'
               '\n' r'\cmidrule(lr){2-5}\cmidrule(l){6-7}' '\n'
               r'Model & AKD1000 & AKD1000 sent. & NC & MobileNet & NC & MobileNet')
    return latex_table(
        f'Mean whole-system power (W) on the Raspberry Pi 5 while inference is paced at {rate:g} windows per second. '
        'AKD1000 runs one window per call or, in the second column, all windows of a sentence per call. NC and MobileNet '
        f'are TFLite INT8 with four threads, one window per call. Idle power was {idle("card_installed")}\\,W with the AKD1000 '
        f'card installed and {idle("card_removed")}\\,W with it removed. Bold marks the lowest power in each row, '
        'separately with the card installed and removed.',
        'tab:pi_paced', heading, rows, '@{}lcccccc@{}', size='scriptsize')


# Written by scripts/pi/measure_scheduling.py --summarize-forward; committed with the paper data.
FORWARD = ROOT / 'paper/access_latex/data/pi_forward.json'
FORWARD_MODELS = {('GRID unseen', 'NC V'): 'grid_v', ('GRID unseen', 'NC AV'): 'grid_av',
                  ('NAVIR overlap', 'NC V'): 'navir_v', ('NAVIR overlap', 'NC AV'): 'navir_av'}


def forward_table(groups):
    """Chip-only forward energy per inference beside the CPU sessions of Table tab:pi_energy."""
    summary = load(FORWARD)
    rows = []
    for name, dataset, _s, tflite, _q, component, *_ in sorted(MODULAR, key=lambda item: (item[1], 'AV' in item[0])):
        result = summary['models'][FORWARD_MODELS[(dataset, name)]]
        busy = [part['host_busy_fraction'] * 100 for part in result['components'].values()]
        low, high = (1000 * value for value in result['chip_mwh_per_window'])
        tflite_energy = 1000 * pi_row(groups, tflite, 'int8', 4)['incremental']
        model = f"{dataset.split()[0]} {name.split()[1]}" + (r'$^{\dagger}$' if 'AV' in name else '')
        chip, reference = f'{low:.1f}--{high:.1f}', f'{tflite_energy:.1f}'
        if high < tflite_energy:  # bold only when the whole estimate range is on one side
            chip = rf'\textbf{{{chip}}}'
        elif low > tflite_energy:
            reference = rf'\textbf{{{reference}}}'
        change = ' to '.join(f'${100 * (value / tflite_energy - 1):+.0f}$' for value in (low, high))
        rows.append(f"{model} & {result['ms_per_window']:.1f} & {min(busy):.0f}--{max(busy):.0f} & "
                    f"{1000 * result['upper_mwh_per_window']:.1f} & {chip} & {reference} & {change} & "
                    f"{1000 * pi_row(groups, component, 'host-snn', 4)['incremental']:.1f} \\\\")
    watts = summary['host_core_watts']
    return latex_table(
        'Forward energy per inference ($\\mu$Wh above idle) of the AKD1000 components, each measured alone without '
        'reprogramming. Time (ms) is the summed chip call time, and busy the share of it with the benchmark process on '
        'a CPU core. Upper charges all energy above idle to the chip. Chip, the estimate, removes the host share at '
        f'{watts[0]:.2f}--{watts[1]:.2f}\\,W per busy core. TFLite (INT8) and SNN (Akida software runtime) give the '
        'incremental CPU energy from Table~\\ref{tab:pi_energy}, and the change is that of Chip relative to TFLite. '
        'Bold marks the lower of Chip and TFLite where the estimate range does not overlap TFLite. '
        '$^{\\dagger}$Without the predictor head, which runs on the CPU.',
        'tab:pi_forward', r'Model & ms & Busy (\%) & Upper & Chip & TFLite & Change (\%) & SNN',
        rows, '@{}lrcrcrcr@{}', size='scriptsize', spacing=2)


def pareto_scores():
    """Float video WER of Figure fig:pareto, read by scripts/paper/plot_pareto.py."""
    return {'navir': {'unseen': wer(stage_report('grid_unseen', 'video', 'F', 'clean')),
                      'overlap': wer(stage_report('grid_overlap', 'video', 'F', 'clean'))},
            'conventional': {'unseen': wer(reports('resubmission/mobilenet_video', None, 'float', 'clean')),
                             'overlap': wer(reports('resubmission/mobilenet_overlap_video', None, 'float', 'clean'))}}


def write(name, *tables, note='Generated by scripts/paper/build_paper_tables.py; do not edit.'):
    (OUTPUT / name).write_text(f'% {note}\n' + '\n'.join(tables))


def main():
    global LATEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest', action='store_true', help='Use the newest runs instead of the pinned paper runs')
    LATEST = parser.parse_args().latest
    write('recognition_main_tables.tex', *main_recognition())
    fold, semantic = fold_tables()
    write('recognition_fold_tables.tex', fold)
    write('semantic_table.tex', semantic)
    write('competitor_table.tex', competitor_table())
    write('quantization_tables.tex', quantization_table())
    write('decoder_table.tex', decoder_table())
    write('export_table.tex', export_table())
    write('akida_wer_table.tex', akida_table())
    write('akida_mapping_table.tex', mapping_table())
    main_table, thread_table = pi_tables()
    write('pi_tables.tex', main_table)
    write('pi_thread_tables.tex', thread_table)
    write('pi_paced_table.tex', scheduling_table())
    write('pi_forward_table.tex', forward_table(pi_acquisitions()))
    write('ablation_tables.tex', *ablation_tables())
    (OUTPUT / 'pareto_wer.json').write_text(json.dumps(pareto_scores(), indent=2) + '\n')
    print('Tables written to', OUTPUT)


if __name__ == '__main__':
    main()
