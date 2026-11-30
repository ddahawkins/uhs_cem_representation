"""Compare DEU storage portfolios under independent EPR and WTIR bounds.

This companion to ``plot_storage_portfolio.py`` plots five adjacent stacked
bars for each matched weather horizon:

    B       bundled baseline (B1)
    EPR     FX1 with only EPR bounded
    WTIR    FX1 with only WTIR bounded
    Both    FX1 with EPR and WTIR both bounded
    Wide    FX1 with neither ratio range tightened (the unbounded reference)

Each formulation is read from its own results directory. The plotting order,
storage classifications, colours and fixed-hydro treatment are inherited
from ``plot_storage_portfolio.py``; only the grouping changes. Missing results
are explicitly marked "n/a", not interpreted as zero storage investment.

Run from the project root, replacing the directory placeholders:

    pixi run python -m scripts.results_analysis.plot_bounds_sensitivity `
        --b-dir hpc/results_wtir_2_soc_pressure `
        --bounded-epr-dir hpc/results_wtir_2_epr_bound_only `
        --bounded-wtir-dir hpc/results_wtir_2_wtir_bound_only `
        --bounded-wtir-epr-dir hpc/results_wtir_2_bounded_configuration `
        --unbounded-both-dir hpc/results_wtir_2_soc_pressure

The figure is a 190 x 60 mm PDF by default; --png also saves a PNG.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

try:
    from . import plot_storage_portfolio as base
except ImportError:  # Support direct execution beside plot_storage_portfolio.py.
    import plot_storage_portfolio as base

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


# scenario ID, short bar label, experiment ID, command-line directory argument
SCENARIOS = (
    ("B", "B", "B1", "b_dir"),
    ("bounded_epr", "EPR", "FX1", "bounded_epr_dir"),
    ("bounded_wtir", "WTIR", "FX1", "bounded_wtir_dir"),
    ("bounded_wtir_epr", "Both", "FX1", "bounded_wtir_epr_dir"),
    ("unbounded_both", "Wide", "FX1", "unbounded_both_dir"),
)

FIGURE_SIZE_MM = (190, 85)


def load_cases(
    directories: dict[str, Path],
) -> dict[str, dict[str, dict[str, object]]]:
    """Read only the matching DEU B1/FX1 cases from each directory."""
    by_scenario: dict[str, dict[str, dict[str, object]]] = {}
    for scenario, label, experiment, _ in SCENARIOS:
        directory = directories[scenario].expanduser()
        print(f"{label}: searching {directory} for DEU_{experiment} results")
        portfolios = base.load_portfolios(
            directory, countries=["DEU"], experiments=(experiment,),
        )
        by_weather: dict[str, dict[str, object]] = {}
        for portfolio in portfolios:
            weather = str(portfolio["weather"])
            if weather in by_weather:
                raise ValueError(
                    f"Duplicate DEU {experiment} result in {directory}: {weather}"
                )
            by_weather[weather] = portfolio
        by_scenario[scenario] = by_weather
        print(f"  Loaded {len(by_weather)} weather horizons")
    return by_scenario


def plot_bounds_comparison(
    cases: dict[str, dict[str, dict[str, object]]],
    output_dir: Path,
    *,
    show_totals: bool = False,
    png: bool = False,
) -> tuple[Path, ...]:
    """Make one DEU panel with five adjacent, technology-stacked portfolios."""
    weather_order = sorted(
        {weather for scenario_cases in cases.values() for weather in scenario_cases},
        key=base._weather_key,
    )
    if not weather_order:
        raise ValueError("No DEU weather horizons found")

    missing = [
        (weather, scenario)
        for weather in weather_order
        for scenario, _, _, _ in SCENARIOS
        if weather not in cases[scenario]
    ]
    if missing:
        warnings.warn(
            f"{len(missing)} missing scenario/weather pairs; marking them n/a: "
            + ", ".join(f"{w} ({s})" for w, s in missing),
            stacklevel=2,
        )

    all_portfolios = [
        portfolio for scenario_cases in cases.values()
        for portfolio in scenario_cases.values()
    ]
    bar_step = 0.82 / len(SCENARIOS)
    bar_width = min(0.32, bar_step * 0.85)
    offsets = {
        scenario: (index - (len(SCENARIOS) - 1) / 2) * bar_step
        for index, (scenario, _, _, _) in enumerate(SCENARIOS)
    }

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }):
        fig, ax = plt.subplots(
            figsize=tuple(mm * base.MM_TO_INCH for mm in FIGURE_SIZE_MM),
        )
        fig.subplots_adjust(left=0.085, right=0.99, top=0.79, bottom=0.28)
        ax.set_title("DEU", loc="left", fontsize=10, weight="bold", pad=5)
        ax.text(
            1.0, 1.045, base._hydro_annotation("DEU", all_portfolios),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            color="0.40", clip_on=False,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("0.50")
        # A modest rotation keeps five labels per window legible and distinct.
        ax.tick_params(axis="x", length=0, pad=2, labelsize=8)
        ax.tick_params(axis="y", length=2.5, pad=2, colors="0.20")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        ax.set_axisbelow(True)
        ax.set_ylabel("Storage capacity (TWh)")
        for index in range(len(weather_order) - 1):
            ax.axvline(index + 0.5, color="0.84", lw=0.55, zorder=0)

        used: set[str] = set()
        totals: list[tuple[float, float]] = []
        max_total = 0.0
        for index, weather in enumerate(weather_order):
            for scenario, _, _, _ in SCENARIOS:
                x = index + offsets[scenario]
                case = cases[scenario].get(weather)
                if case is None:
                    ax.text(
                        x, 0.08, "n/a", ha="center", va="bottom", fontsize=7,
                        rotation=90, color="0.45",
                        transform=ax.get_xaxis_transform(),
                    )
                    continue
                bottom = 0.0
                capacities = case["capacities"]
                for tech in base.TECHNOLOGY_ORDER:
                    height = float(capacities.get(tech, 0.0))
                    if height <= 1e-12:
                        continue
                    used.add(tech)
                    ax.bar(
                        x, height, bottom=bottom, width=bar_width,
                        facecolor=base.TECH_COLORS[tech], edgecolor="white",
                        linewidth=0.25, zorder=3,
                    )
                    bottom += height
                totals.append((x, bottom))
                max_total = max(max_total, bottom)

        ax.set_xticks(
            [i + offsets[scenario]
             for i in range(len(weather_order))
             for scenario, _, _, _ in SCENARIOS],
            [label for _ in weather_order for _, label, _, _ in SCENARIOS],
        )
        for tick in ax.get_xticklabels():
            tick.set_rotation(45)
            tick.set_horizontalalignment("right")
            tick.set_rotation_mode("anchor")
        ax.set_xlim(-0.52, max(0.5, len(weather_order) - 0.48))
        for i, weather in enumerate(weather_order):
            ax.text(
                i, -0.26, base._weather_label_short(weather),
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color="0.20", clip_on=False,
            )

        if max_total <= 1e-10:
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 1])
            ax.text(
                0.5, 0.55, "No model-selected storage", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color="0.40",
            )
        else:
            ax.set_ylim(0, max_total * (1.20 if show_totals else 1.07))
            if show_totals:
                for x, total in totals:
                    if total <= 1e-10:
                        continue
                    ax.annotate(
                        f"{total:.2f}" if total < 1 else f"{total:.1f}",
                        xy=(x, total), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, color="0.25",
                    )

        handles = base._legend_handles(used)
        if handles:
            fig.legend(
                handles=base._legend_row_major(handles, len(handles)),
                loc="upper center", bbox_to_anchor=(0.54, 0.985),
                ncol=len(handles), frameon=False, fontsize=9,
                handlelength=0.85, handletextpad=0.35, columnspacing=0.9,
            )
        fig.text(
            0.54, 0.04,
            "FX variants: EPR = EPR bound only; WTIR = WTIR bound only; "
            "Both = both bounded; Wide = neither bound tightened.",
            ha="center", va="center", fontsize=8, color="0.35",
        )
        return base._save(
            fig, output_dir / "storage_portfolio_DEU_bounds_sensitivity.pdf",
            png=png,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-dir", type=Path, required=True,
                        help="Directory containing the DEU_B1_weather_*.nc runs")
    parser.add_argument("--bounded-epr-dir", type=Path, required=True,
                        help="Directory containing DEU_FX1 runs with EPR bounded")
    parser.add_argument("--bounded-wtir-dir", type=Path, required=True,
                        help="Directory containing DEU_FX1 runs with WTIR bounded")
    parser.add_argument("--bounded-wtir-epr-dir", type=Path, required=True,
                        help="Directory containing DEU_FX1 runs with both bounded")
    parser.add_argument("--unbounded-both-dir", type=Path, required=True,
                        help="Directory containing DEU_FX1 runs with wide bounds")
    parser.add_argument("--output-dir", type=Path,
                        default=base.DEFAULT_OUTPUT_DIR / "bounds_sensitivity")
    parser.add_argument("--show-totals", action="store_true",
                        help="Annotate each bar with its total storage capacity")
    parser.add_argument("--png", action="store_true",
                        help="Also export a 300-dpi PNG")
    args = parser.parse_args()

    directories = {
        scenario: getattr(args, arg_name)
        for scenario, _, _, arg_name in SCENARIOS
    }
    cases = load_cases(directories)
    for output in plot_bounds_comparison(
        cases, args.output_dir, show_totals=args.show_totals, png=args.png,
    ):
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
