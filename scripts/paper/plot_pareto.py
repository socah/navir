"""Generate the GRID complexity-versus-WER Pareto figure."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


LITERATURE_MODELS = {
    "LipNet (2016)": {"flops": 10.69, "params": 4.57, "unseen": 11.40, "overlap": 4.80},
    "Landmark-Guided (2024)": {
        "flops": 15.26,
        "params": 10.82,
        "unseen": 10.21,
        "overlap": 1.83,
    },
    "HLR-Net (2021)": {"flops": 87.03, "params": 4.91, "unseen": 9.70, "overlap": 3.30},
}

# Retained sentence-level architecture estimates, not newly profiled checkpoint costs.
NAVIR_COMPLEXITY = {"flops": 2.24, "params": 1.49}


def load_json(path):
    with open(path, encoding="utf-8") as input_file:
        return json.load(input_file)


def load_result(name, stats_path, unseen_path, overlap_path, decoder):
    stats = load_json(stats_path)
    evaluations = {
        "unseen": load_json(unseen_path),
        "overlap": load_json(overlap_path),
    }
    result = {
        "flops": stats["flops_per_sentence"] / 1e9,
        "params": stats["parameters"] / 1e6,
    }
    for split, evaluation in evaluations.items():
        try:
            result[split] = evaluation["decoders"][decoder]["wer"] * 100.0
        except KeyError as error:
            raise ValueError(
                f"{split} evaluation for {name!r} has no {decoder!r} WER"
            ) from error
    return result


def load_paper_baseline(wer_path, stats_paths):
    """Conventional video model: profiled compute cost with the paper's float WER."""
    scores = load_json(wer_path)["conventional"]
    stats = [load_json(path) for path in stats_paths]
    costs = {(row["flops_per_sentence"], row["parameters"]) for row in stats}
    if len(costs) != 1:
        raise ValueError("Baseline split architectures have different costs")
    return {"flops": stats[0]["flops_per_sentence"] / 1e9, "params": stats[0]["parameters"] / 1e6, **scores}


def load_paper_navir(wer_path):
    """NAVIR video model: architecture-level cost with the paper's float WER."""
    return {**NAVIR_COMPLEXITY, **load_json(wer_path)["navir"]}


def pareto_frontier(models, split):
    """Return points not dominated on both lower FLOPs and lower WER."""
    points = [
        (values["flops"], values[split], name)
        for name, values in models.items()
    ]
    frontier = []
    for point in points:
        x, y, name = point
        dominated = any(
            other_x <= x
            and other_y <= y
            and (other_x < x or other_y < y)
            for other_x, other_y, other_name in points
            if other_name != name
        )
        if not dominated:
            frontier.append(point)
    return sorted(frontier)


def load_auto_avsr(stats_path):
    stats = load_json(stats_path)
    return {"flops": stats["flops_per_sentence_lower_bound"] / 1e9,
            "params": stats["parameters"] / 1e6,
            "external_wer": stats["wer_percent"]}


def plot(models, navir_names, output):
    fig, ax = plt.subplots(figsize=(10.14, 7.48))
    has_external = any("external_wer" in values for values in models.values())
    ax.set_xscale("log")
    all_flops = [values["flops"] for values in models.values()]
    all_wers = [values[split] for values in models.values()
                for split in ("unseen", "overlap", "external_wer") if split in values]
    ax.set_xlim(max(min(all_flops) * 0.65, 0.01), max(all_flops) * 4.0)
    ax.set_ylim(0, max(42, max(all_wers) + (20 if any("external_wer" in v for v in models.values()) else 5)))
    ax.grid(True, linestyle=":", color="#bdbdbd", alpha=0.8)

    literature_names = [name for name in models if name not in navir_names
                        and "external_wer" not in models[name]]
    for names, colors, label in (
        (literature_names, ("#2f88d8", "#e15a2a"), None),
        ([name for name in models if name in navir_names], ("#1b9e77", "#66a61e"), "Evaluated models"),
    ):
        if not names:
            continue
        xs = [models[name]["flops"] for name in names]
        sizes = [models[name]["params"] * 120 for name in names]
        ax.scatter(
            xs, [models[name]["unseen"] for name in names], s=sizes,
            color=colors[0], edgecolor="white", alpha=0.85, zorder=3, label=label,
        )
        ax.scatter(
            xs, [models[name]["overlap"] for name in names], s=sizes,
            marker="D", color=colors[1], edgecolor="white", alpha=0.85, zorder=3,
        )

    for split, color in (("unseen", "#79b4e8"), ("overlap", "#ef9678")):
        # Never draw a frontier across incompatible recognition protocols.
        current = {name: values for name, values in models.items() if name in navir_names}
        frontier = pareto_frontier(current, split)
        ax.plot(
            [point[0] for point in frontier],
            [point[1] for point in frontier],
            "--", color=color, alpha=0.9, zorder=2,
        )

    offsets = {
        ("NAVIR", "unseen"): (10, 21),
        ("NAVIR", "overlap"): (10, 8),
        ("LipNet (2016)", "unseen"): (-8, 14),
        ("LipNet (2016)", "overlap"): (-8, 10),
        ("Landmark-Guided (2024)", "unseen"): (10, 10),
        ("Landmark-Guided (2024)", "overlap"): (10, 8),
        ("HLR-Net (2021)", "unseen"): (10, -5),
        ("HLR-Net (2021)", "overlap"): (10, -10),
    }
    right_aligned = {("LipNet (2016)", "unseen"), ("LipNet (2016)", "overlap")}
    for name, values in models.items():
        if "external_wer" in values:
            ax.scatter([values["flops"]], [values["external_wer"]], s=values["params"] * 120,
                       color="#8e5ea2", alpha=0.22, edgecolor="#8e5ea2", zorder=2)
            ax.annotate(f"Auto-AVSR (VO; whole GRID): {values['external_wer']:.2f}%\n"
                        f"No GRID fine-tuning\n{values['params']:.2f} M params; cost ≥{values['flops']:.2f} GFLOPs",
                        (values["flops"], values["external_wer"]), xytext=(0, 18),
                        textcoords="offset points", ha="center", fontsize=12, color="#633b74")
            ax.annotate("", xy=(values["flops"] * 1.8, values["external_wer"]),
                        xytext=(values["flops"], values["external_wer"]),
                        arrowprops={"arrowstyle": "->", "color": "#633b74", "lw": 1.5})
            continue
        for split in ("unseen", "overlap"):
            key = (name, split)
            default_offset = (10, 8 if split == "unseen" else -12)
            ax.annotate(
                name,
                (values["flops"], values[split]),
                xytext=offsets.get(key, default_offset), textcoords="offset points",
                fontsize=14, color="#444444",
                ha="right" if key in right_aligned else "left",
            )

    size_values = (1.5, 5.0, 11.0)
    handles = [plt.scatter([], [], s=size * 120, color="#aaaaaa", alpha=0.8) for size in size_values]
    size_legend = ax.legend(
        handles, [f"{size:.1f} M params" for size in size_values],
        title="Bubble area = param count", loc="center right",
        bbox_to_anchor=(0.98, 0.32 if has_external else 0.52), framealpha=0.8, fontsize=14,
        title_fontsize=15, labelspacing=1.1,
    )
    ax.add_artist(size_legend)

    unseen_handle = Line2D(
        [], [], linestyle="none", marker="o", markersize=12,
        markerfacecolor="#2f88d8", markeredgecolor="white",
    )
    overlap_handle = Line2D(
        [], [], linestyle="none", marker="D", markersize=12,
        markerfacecolor="#e15a2a", markeredgecolor="white",
    )
    current_handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=10,
               markerfacecolor="#1b9e77", markeredgecolor="none"),
        Line2D([], [], linestyle="none", marker="D", markersize=10,
               markerfacecolor="#66a61e", markeredgecolor="none"),
    ]
    legend_handles = [*current_handles, unseen_handle, overlap_handle]
    legend_labels = ["Unseen speakers (current, grammar)", "Overlap (current, grammar)",
                     "Unseen speakers (literature)", "Overlap (literature)"]
    if any("external_wer" in values for values in models.values()):
        legend_handles.append(Line2D([], [], linestyle="none", marker="o", markersize=10,
                                     markerfacecolor="#8e5ea2", markeredgecolor="none"))
        legend_labels.append("Auto-AVSR (out-of-domain)")
    ax.legend(
        legend_handles, legend_labels,
        loc="upper left" if has_external else "upper right",
        frameon=False, fontsize=15, labelspacing=0.8,
    )

    ax.set_xlabel("GFLOPs (log scale)", fontsize=20)
    energy_axis = ax.secondary_xaxis("top", functions=(lambda x: x * 1.85, lambda x: x / 1.85))
    energy_axis.set_xlabel("Theoretical ANN arithmetic energy (mJ, 3.7 pJ/MAC)", fontsize=15)
    energy_axis.tick_params(labelsize=14)
    ax.set_ylabel("Word Error Rate (%)", fontsize=20)
    ax.tick_params(labelsize=16)
    ax.set_yticks(range(0, int(ax.get_ylim()[1]) + 1, 5))
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=100)
    plt.close(fig)


def main(args):
    generated = Path(__file__).resolve().parents[2] / "paper/access_latex/generated"
    models = {**LITERATURE_MODELS, "NAVIR": load_paper_navir(generated / "pareto_wer.json")}
    navir_names = {"NAVIR"}
    if args.paper_baseline:
        models["MobileNetV2–TCN"] = load_paper_baseline(
            generated / "pareto_wer.json",
            [generated / f"conventional_video_{split}_stats.json" for split in ("unseen", "overlap")],
        )
        navir_names.add("MobileNetV2–TCN")
    for name, stats, unseen, overlap in args.result:
        if name in models:
            raise ValueError(f"duplicate model name: {name}")
        models[name] = load_result(name, stats, unseen, overlap, args.decoder)
        navir_names.add(name)
    plot(models, navir_names, Path(args.output).resolve())


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result", action="append", nargs=4, default=[],
        metavar=("NAME", "STATS_JSON", "UNSEEN_JSON", "OVERLAP_JSON"),
        help="add a model from compute_efficient_baseline_stats and evaluation reports",
    )
    parser.add_argument("--decoder", default="greedy")
    parser.add_argument("--paper-baseline", action="store_true",
                        help="add the profiled conventional V baseline using frozen manuscript grammar WER")
    parser.add_argument(
        "--output", default=str(root / "paper/access_latex/figures/fig_pareto.png"),
    )
    main(parser.parse_args())
