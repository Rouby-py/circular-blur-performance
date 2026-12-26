"""Reproduce the local performance tables and figures from raw_timings.csv."""

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median


REPORT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 4289, 4288
RADII = (7, 11, 15)
WORKERS = (1, 2, 4, 8)
GROUPS = ("8x8", "16x8", "16x16")
TARGET_EFFICIENCY = 0.70
MATCHED = {"Java threads": "Java sequential", "MPI": "C++ sequential",
           "OpenCL": "C++ sequential"}


@dataclass(frozen=True)
class Measurement:
    series: str
    implementation: str
    radius: int
    workers: int | None
    group: str
    metric: str
    trials: tuple[float, ...]

    @property
    def median(self):
        return median(self.trials)

    @property
    def key(self):
        return self.series, self.implementation, self.radius, self.workers, self.group, self.metric


def read_measurements():
    with (REPORT / "raw_timings.csv").open(newline="", encoding="utf-8") as file:
        records = []
        for row in csv.DictReader(file):
            trials = tuple(float(row[f"trial_{trial}_ms"]) for trial in (1, 2, 3))
            if any(not math.isfinite(time) or time <= 0 for time in trials):
                raise ValueError(f"Invalid timing in {row}")
            records.append(Measurement(
                row["series"], row["implementation"], int(row["radius_px"]),
                int(row["workers"]) if row["workers"] else None,
                row["work_group"], row["metric"], trials))

    index = {row.key: row for row in records}
    if len(index) != len(records):
        raise ValueError("Duplicate measurement configuration")
    for radius in RADII:
        for implementation in ("Java sequential", "C++ sequential"):
            index["local", implementation, radius, 1, "", "total"]
        for implementation in ("Java threads", "MPI"):
            for workers in WORKERS:
                index["local", implementation, radius, workers, "", "total"]
        for group in GROUPS:
            for metric in ("kernel", "transfers", "total"):
                index["local", "OpenCL", radius, None, group, metric]
    return records, index


def median_time(index, implementation, radius, workers=1, group="", metric="total"):
    return index["local", implementation, radius, workers, group, metric].median


def workload(radius, width=WIDTH, height=HEIGHT):
    disk = [(dx, dy) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1) if dx * dx + dy * dy <= radius * radius]
    visits = sum(max(0, width - abs(dx)) * max(0, height - abs(dy)) for dx, dy in disk)
    return len(disk), visits


def amdahl_fraction(index, implementation, radius):
    baseline = median_time(index, MATCHED[implementation], radius)
    points = [(1 / p, median_time(index, implementation, radius, p) / baseline)
              for p in WORKERS if p > 1]
    numerator = sum((1 - x) * (observed - x) for x, observed in points)
    denominator = sum((1 - x) ** 2 for x, _ in points)
    return max(0, min(1, numerator / denominator))


def metric_rows(records, index):
    rows = []
    fits = {(implementation, radius): amdahl_fraction(index, implementation, radius)
            for implementation in ("Java threads", "MPI") for radius in RADII}
    for row in records:
        radius, p, implementation = row.radius, row.workers, row.implementation
        _, visits = workload(radius)
        entry = dict(series=row.series, implementation=implementation, radius_px=radius,
                     workers=p, work_group=row.group, metric=row.metric, median_ms=row.median,
                     min_ms=min(row.trials), max_ms=max(row.trials),
                     clipped_neighbor_visits=visits if row.metric == "total" else None)
        if row.metric == "total":
            common = median_time(index, "Java sequential", radius)
            baseline = MATCHED.get(implementation, implementation)
            t1 = median_time(index, baseline, radius)
            speedup = t1 / row.median
            entry.update(common_t1_ms=common, speedup_vs_java=common / row.median,
                         matched_baseline=baseline, matched_t1_ms=t1, speedup_matched=speedup)
            if p and implementation in ("Java threads", "MPI"):
                efficiency = speedup / p
                entry.update(efficiency=efficiency, redundancy=1, utilization_model=efficiency,
                             quality=speedup * efficiency)
                if p > 1:
                    overhead = p * row.median - t1
                    required_t1 = overhead * TARGET_EFFICIENCY / (1 - TARGET_EFFICIENCY)
                    entry.update(karp_flatt=(1 / speedup - 1 / p) / (1 - 1 / p),
                                 overhead_ms=overhead, target_efficiency=TARGET_EFFICIENCY,
                                 required_t1_ms=required_t1,
                                 required_neighbor_visits=round(visits * required_t1 / t1)
                                 if required_t1 > 0 else None,
                                 superlinear="yes" if speedup > p else "no")
                    if row.series == "local":
                        fraction = fits[implementation, radius]
                        entry.update(amdahl_f=fraction, amdahl_speedup=1 / (fraction + (1 - fraction) / p))
            elif implementation == "OpenCL":
                transfers = median_time(index, implementation, radius, None, row.group, "transfers")
                entry.update(transfer_share=transfers / row.median)
        rows.append(entry)
    return rows


def near_time_rows(index):
    """Select existing measured cases nearest the radius-7 single-worker budget."""
    choices = []
    for implementation in ("Java threads", "MPI"):
        baseline = MATCHED[implementation]
        budget = median_time(index, baseline, RADII[0])
        for p in WORKERS[1:]:
            radius = min(RADII, key=lambda r: abs(median_time(index, implementation, r, p) - budget))
            observed = median_time(index, implementation, radius, p)
            choices.append(dict(implementation=implementation, workers=p, radius_px=radius,
                                target_ms=budget, observed_ms=observed,
                                deviation=(observed - budget) / budget,
                                neighbor_visits=workload(radius)[1]))
    return choices


def write_csv(filename, rows):
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with (REPORT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9f}" if isinstance(value, float) else value
                             for key, value in row.items()})


def make_figures(index):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.24})
    colors = ("#24608b", "#bc5b26", "#26776a")
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.1), layout="constrained")
    for column, implementation in enumerate(("Java threads", "MPI")):
        speed_axis, efficiency_axis = axes[:, column]
        speed_axis.plot(WORKERS, WORKERS, "--", color="0.35", label="Ideal")
        efficiency_axis.axhline(1, linestyle="--", color="0.35")
        for radius, color, marker in zip(RADII, colors, ("o", "s", "^")):
            baseline = median_time(index, MATCHED[implementation], radius)
            speedups = [baseline / median_time(index, implementation, radius, p) for p in WORKERS]
            speed_axis.plot(WORKERS, speedups, marker=marker, color=color, label=f"Radius {radius}")
            efficiency_axis.plot(WORKERS, [s / p for s, p in zip(speedups, WORKERS)],
                                 marker=marker, color=color)
        speed_axis.set(title=f"{implementation} speedup", ylabel="Speedup", ylim=(0, 8.35))
        efficiency_axis.set(title=f"{implementation} efficiency", ylabel="Efficiency",
                            xlabel="Workers or ranks", ylim=(0, 1.12))
        efficiency_axis.yaxis.set_major_formatter(PercentFormatter(1))
        for axis in (speed_axis, efficiency_axis):
            axis.set_xticks(WORKERS)
        speed_axis.legend(fontsize=8, loc="upper left")
    fig.savefig(figures / "cpu_mpi_scaling.png", dpi=220)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    visits = [workload(radius)[1] / 1e9 for radius in RADII]
    configurations = [("Java sequential", 1, "", "Java sequential"),
                      ("C++ sequential", 1, "", "C++ sequential"),
                      ("Java threads", 8, "", "Java, 8 threads"),
                      ("MPI", 8, "", "MPI, 8 local ranks"),
                      ("OpenCL", None, "16x16", "OpenCL, 16×16")]
    for color, marker, (implementation, workers, group, label) in zip(
            (*colors, "#655090", "#3d4655"), ("o", "s", "^", "D", "P"), configurations):
        values = [median_time(index, implementation, radius, workers, group) for radius in RADII]
        axis.plot(visits, values, label=label, marker=marker, color=color)
    axis.set(yscale="log", ylabel="Median total time (ms)",
             xlabel="Clipped neighbor visits (billions)")
    axis.set_xticks(visits, [f"{n:.2f}\nRadius {r}" for n, r in zip(visits, RADII)])
    axis.legend(fontsize=8, loc="center right")
    fig.savefig(figures / "workload_scaling.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots", action="store_true", help="Also regenerate PNG figures (requires matplotlib).")
    options = parser.parse_args()
    records, index = read_measurements()
    write_csv("calculated_metrics.csv", metric_rows(records, index))
    write_csv("workloads.csv", [dict(radius_px=radius, width=WIDTH, height=HEIGHT,
                                   interior_samples=workload(radius)[0],
                                   clipped_neighbor_visits=workload(radius)[1])
                               for radius in RADII])
    write_csv("near_time_comparisons.csv", near_time_rows(index))
    if options.plots:
        make_figures(index)
    print(f"Processed {len(records)} timing series with {sum(len(row.trials) for row in records)} values.")


if __name__ == "__main__":
    main()
