"""TDC II 1.1 catalog counts and the two teaching figures."""

import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, StrMethodFormatter
from numpy.lib import format as npy_format


def frequency_edges(first_hz, nyquist_hz, t_obs_s):
    """Original adaptive search windows from learn_TDCII/utils.py."""
    if not np.isfinite([first_hz, nyquist_hz, t_obs_s]).all() or not (
        0 < first_hz < nyquist_hz and t_obs_s > 0
    ):
        raise ValueError("Expected 0 < first_hz < nyquist_hz and t_obs_s > 0")
    chirp_mass = (1.4**2) ** (3 / 5) / (2 * 1.4) ** (1 / 5)
    mass_seconds = chirp_mass * 2e30 * 6.674e-11 / (3e8)**3
    edges = [first_hz]
    while edges[-1] < nyquist_hz:
        f = edges[-1]
        fdot = 96 / (5 * np.pi * mass_seconds**2) * (np.pi * mass_seconds * f) ** (11 / 3)
        half_width = f * 2e-4 + fdot * t_obs_s + 8 / 31536000
        edges.append(f + 2 * half_width)
    return np.array(edges)


def count_matches(reference, sample):
    """Match exact f0 values, using each occurrence at most once."""
    x, nx = np.unique(reference, return_counts=True)
    y, ny = np.unique(sample, return_counts=True)
    _, ix, iy = np.intersect1d(x, y, assume_unique=True, return_indices=True)
    return np.minimum(nx[ix], ny[iy]).sum()


def sections(size, chunk_rows):
    for start in range(0, size, chunk_rows):
        yield slice(start, min(start + chunk_rows, size))


def frequency_counts(catalog, snr_h5, resolved_iter1, *, t_obs_s=31558140,
                     cadence_s=5, snr_min=7, tail_hz=(.008, .009, .0095, .01, .02, .03, .04),
                     chunk_rows=500_000, trusted_object_npy=False):
    """Read the TDC catalog and fixed-format gwg HDF5 in bounded batches."""
    if cadence_s <= 0 or snr_min <= 0 or chunk_rows <= 0:
        raise ValueError("cadence_s, snr_min and chunk_rows must be positive")
    tail_hz = np.asarray(tail_hz, dtype=float)
    nyquist_hz = 0.5 / cadence_s
    if tail_hz.ndim != 1 or not tail_hz.size or not np.all((tail_hz > 0) & (tail_hz <= nyquist_hz)):
        raise ValueError("tail_hz must contain cutoffs in (0, Nyquist]")
    start_tail = tail_hz.min()

    truth = np.load(catalog, mmap_mode="r", allow_pickle=False)
    if truth.ndim != 2 or truth.shape[1] != 9 or not len(truth):
        raise ValueError("Expected TDC GB_Catalog_Alternative.npy with shape (N, 9)")
    f0 = truth[:, 1]
    edges = frequency_edges(float(f0.min()), nyquist_hz, t_obs_s)

    def aggregate(frequencies, accepted, counts, tail):
        frequencies = frequencies[accepted & (frequencies <= nyquist_hz)]
        counts += np.histogram(frequencies, bins=edges)[0]
        tail.append(frequencies[frequencies >= start_tail])

    all_counts = np.zeros(edges.size - 1, dtype=np.int64)
    all_tail = []
    for rows in sections(len(f0), chunk_rows):
        f = f0[rows]
        aggregate(f, f > 0, all_counts, all_tail)

    loud_counts = np.zeros_like(all_counts)
    loud_tail = []
    selected_total = 0
    with h5py.File(snr_h5, "r") as handle:
        group = handle["cat"]
        columns = group["block1_items"].asstr()[:].tolist()
        table = group["block1_values"]
        f_col = columns.index("Frequency")
        snr_col = columns.index("snr2")
        selected_columns = sorted([f_col, snr_col])
        n_loaded = len(table)
        for rows in sections(n_loaded, chunk_rows):
            block = table[rows, selected_columns]
            f = block[:, selected_columns.index(f_col)]
            snr2 = block[:, selected_columns.index(snr_col)]
            accepted = (f > 0) & np.isfinite(f) & np.isfinite(snr2) & (snr2 >= snr_min**2)
            selected_total += np.count_nonzero(accepted)
            aggregate(f, accepted, loud_counts, loud_tail)

    # Legacy gwg stores a pickled object field (Name). Enable only for a trusted project file.
    resolved = np.load(resolved_iter1, allow_pickle=trusted_object_npy)
    red_f = resolved["Frequency"]
    resolved_counts = np.zeros_like(all_counts)
    red_tail = []
    aggregate(red_f, red_f > 0, resolved_counts, red_tail)

    a, g, r = [np.concatenate(parts) for parts in (all_tail, loud_tail, red_tail)]
    tail_counts = []
    for threshold in tail_hz:
        a_cut, g_cut, r_cut = (f[f >= threshold] for f in (a, g, r))
        tail_counts.append([len(a_cut), len(g_cut), len(r_cut), count_matches(a_cut, r_cut)])

    return dict(edges=edges, all_counts=all_counts, loud_counts=loud_counts,
                resolved_counts=resolved_counts, tail_hz=tail_hz, tail_counts=np.array(tail_counts),
                n_catalog=len(f0), n_loaded=n_loaded, n_loud=selected_total,
                n_resolved=len(red_f), t_obs_s=t_obs_s, cadence_s=cadence_s, snr_min=snr_min)


def read_frequency_snapshot(path):
    with np.load(path, allow_pickle=False) as snapshot:
        return dict(snapshot)


def write_iteration_csv(path, counts):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["iteration", "count"])
        writer.writerows(enumerate(counts))


def iteration_counts(source, through):
    """Load one run as CSV or read row counts from its NPY headers."""
    source = Path(source)
    if source.is_file():
        with source.open(newline="", encoding="utf-8") as stream:
            rows = [(int(r["iteration"]), int(r["count"])) for r in csv.DictReader(stream)]
        if [i for i, _ in rows] != list(range(len(rows))) or len(rows) <= through:
            raise ValueError(f"{source}: expected consecutive iterations 0 through {through}")
        counts = [n for _, n in rows[:through + 1]]
    else:
        counts = []
        for i in range(through + 1):
            path = source / f"subtracted_cat_iter{i}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Missing iteration {i}: {path}")
            with path.open("rb") as stream:
                version = npy_format.read_magic(stream)
                if version == (1, 0):
                    header = npy_format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    header = npy_format.read_array_header_2_0(stream)
                else:
                    raise ValueError(f"Unsupported NPY version {version}: {path}")
            shape, _, _ = header
            if len(shape) != 1:
                raise ValueError(f"Expected one row dimension: {path}")
            counts.append(shape[0])
    if through < 1 or min(counts) < 0:
        raise ValueError("Expected iteration 0, at least one performed round, and nonnegative counts")
    return np.asarray(counts, dtype=np.int64)


def plot_frequency(data):
    figure, ax = plt.subplots(figsize=(10.4, 5.8), layout="constrained")
    edges = data["edges"]
    for key, label, color, alpha in (
        ("all_counts", "GBs catalog", "#476fb9", .52),
        ("loud_counts", f"Loaded (SNR ≥ {float(data['snr_min']):g})", "#23823a", .67),
        ("resolved_counts", "Resolvable Iter1", "#d93521", .88),
    ):
        values = np.where(data[key] > 0, data[key], .65)
        ax.stairs(values, edges, baseline=.65, fill=True, color=color, alpha=alpha,
                  linewidth=.42, label=label)
    peak = max(np.max(data[key]) for key in ("all_counts", "loud_counts", "resolved_counts"))
    ax.set(xscale="log", yscale="log", ylim=(.65, max(2, 1.75 * peak)),
           xlabel=r"Frequency $f_0$ [Hz]", ylabel="Sources per window",
           title="Galactic binaries per adaptive frequency window")
    ax.grid(which="both", linestyle=":", alpha=.25)
    ax.legend(loc="upper right")
    return figure


def plot_iterations(counts, n_loaded, markers):
    figure, ax = plt.subplots(figsize=(8.1, 4.7), layout="constrained")
    completed = np.cumsum(counts[1:])
    values = completed[markers - 1]
    initial = f"{counts[0]:,}" if n_loaded is None else f"{counts[0]:,}/{int(n_loaded):,}"
    ax.axhline(counts[0], color=".65", linestyle="--", label=f"Initial candidates ({initial})")
    ax.plot(markers, values, "o-", color="#355ba4", label="Cumulative subtracted count")
    ticks = list(markers)
    if len(ticks) > 1 and ticks[-1] < 1.10 * ticks[-2]:
        ticks.pop(-2)  # Close final rounds still get markers without overlapping tick labels.
    ax.set(xscale="log", xticks=ticks, xlabel="Iteration number (log scale)",
           ylabel="Cumulative subtracted count", title="Cumulative subtracted count per iteration")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.tick_params(axis="x", labelsize=9)
    if np.all(values > 0):
        ax.set_yscale("log")
        ymax = max(counts[0], max(values))
        ticks = [t for t in (5000, 10000, 20000, 110000) if .6 * min(values) <= t <= 1.17 * ymax]
        if ticks:
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.set_ylim(min(.85 * min(values), ticks[0]), max(1.09 * ymax, 1.02 * ticks[-1]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(which="both", linestyle="--", alpha=.24)
    ax.legend(frameon=False, loc="center left")
    return figure
