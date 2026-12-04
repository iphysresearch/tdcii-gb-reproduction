"""Run TDC raw catalog → instrumental PSD and TDI → iterative subtraction → figures."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np

from .analysis import frequency_counts, iteration_counts, plot_frequency, plot_iterations, write_iteration_csv
from .catalog import generate_inputs
from .catalog_io import read_input_h5
from .noise import instrument_psd
from .running_median import native_available
from .subtraction import subtract_sources


def load_config(path, profile):
    path = path.resolve()
    settings = json.loads(path.read_text(encoding="utf-8"))
    paths = {key: str((path.parent / item).resolve()) if item is not None else None
             for key, item in settings["paths"].items()}
    values = {**settings["common"], **settings["profiles"][profile]}
    for key in ("cadence_s", "duration_s", "snr_min", "wave_batch_size",
                "oversample", "noise_workers", "median_bins", "max_iterations"):
        if values[key] <= 0:
            raise ValueError(f"{key} must be positive")
    return dict(profile=profile, paths=paths, **values)


def write_json(path, values):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_waveform(config):
    from gbgpu.gbgpu import GBGPU

    if config["use_gpu"]:
        import cupy

        cupy.cuda.Device(config["gpu_device"]).use()
    return GBGPU(use_gpu=config["use_gpu"], orbit_file=config["paths"]["orbit"], unequal_arm=True)


def load_noise(path):
    with np.load(path, allow_pickle=False) as data:
        noise = {channel: data[channel] for channel in ("f", "A", "E", "T")}
    f = noise["f"]
    if f.ndim != 1 or f.size < 2 or not np.isfinite(f).all() or not np.all(np.diff(f) > 0):
        raise ValueError(f"{path}: expected a finite increasing frequency grid")
    for channel in "AET":
        psd = noise[channel]
        if psd.shape != f.shape or not np.all(np.isfinite(psd) & (psd > 0)):
            raise ValueError(f"{path}: expected a positive finite PSD over 'f' for {channel}")
    return noise


def generate(run_dir, config, log):
    catalog = Path(config["paths"]["catalog"])
    if not catalog.is_file():
        raise FileNotFoundError(f"Set paths.catalog to the original TDC NPY: {catalog}")
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "run_config.json", config)

    sys.path.insert(0, config["paths"]["triangle_root"])
    noise_path = config["paths"]["noise_psd"]
    if noise_path is None:
        log.info("Simulating Triangle A/E/T instrument PSD, seed=%s", config["seed"])
        noise = instrument_psd(config["paths"]["orbit"], duration=config["duration_s"],
                               dt=config["cadence_s"], workers=config["noise_workers"], seed=config["seed"])
    else:
        log.info("Reading explicit PSD input %s", noise_path)
        noise = load_noise(Path(noise_path))
    np.savez(run_dir / "instrument_psd.npz", **noise)
    waveform = make_waveform(config)
    subset = run_dir / "input_catalog_subset.npy" if config["max_sources"] is not None else None
    log.info("Building out_data.h5 from %s", catalog)
    stats = generate_inputs(
        catalog, run_dir / "out_data.h5", waveform=waveform, noise=noise,
        duration=config["duration_s"], cadence=config["cadence_s"],
        max_sources=config["max_sources"], batch_size=config["wave_batch_size"],
        oversample=config["oversample"],
        truth_subset_path=subset,
    )
    write_json(run_dir / "generation.json", stats)
    log.info("Generated %s", stats)


def subtract(run_dir, config, log):
    destination = run_dir / "iterations"
    if destination.is_dir():
        log.info("Reusing completed iteration outputs in %s", destination)
        return completed_counts(destination, config["max_iterations"])
    waveform = make_waveform(config)
    log.info("Running median backend: %s", "native exact" if native_available() else "SciPy")
    instrument = load_noise(run_dir / "instrument_psd.npz")
    catalog, tdi = read_input_h5(run_dir / "out_data.h5")
    with TemporaryDirectory(prefix=".subtract-", dir=run_dir) as temporary:
        scratch = Path(temporary)
        counts = subtract_sources(catalog, tdi, instrument, waveform,
                                  config=config, directory=scratch, logger=log)
        np.testing.assert_array_equal(counts, completed_counts(scratch, config["max_iterations"]))
        scratch.rename(destination)

    return counts


def completed_counts(path, maximum):
    last = len(list(path.glob("subtracted_cat_iter*.npy"))) - 1
    if not 1 <= last <= maximum:
        raise ValueError(f"Expected between 1 and {maximum} completed iterations in {path}")
    counts = iteration_counts(path, last)
    if counts[1:].sum() > counts[0]:
        raise ValueError(f"Cumulative count exceeds the starting candidates in {path}")
    return counts


def make_figures(run_dir, config, counts):
    iterations_dir = run_dir / "iterations"
    catalog = run_dir / "input_catalog_subset.npy"
    if not catalog.is_file():
        catalog = Path(config["paths"]["catalog"])
    data = frequency_counts(
        catalog, run_dir / "out_data.h5", iterations_dir / "subtracted_cat_iter1.npy",
        t_obs_s=config["duration_s"], cadence_s=config["cadence_s"],
        snr_min=config["snr_min"], trusted_object_npy=True,
    )
    np.savez_compressed(run_dir / "frequency_counts.npz", **data)
    write_iteration_csv(run_dir / "iteration_counts.csv", counts)
    results = run_dir / "results"
    results.mkdir(exist_ok=True)
    rounds = np.arange(1, len(counts))
    marker_rounds = rounds[(rounds <= 10) | np.isin(rounds, [50, 100, rounds[-1]])]
    for filename, fig in [
        ("01_frequency_windows.png", plot_frequency(data)),
        ("02_cumulative_subtraction.png", plot_iterations(counts, data["n_loaded"], marker_rounds)),
    ]:
        if config["max_sources"] is not None:
            fig.axes[0].set_title(f"{fig.axes[0].get_title()} · pilot")
        fig.savefig(results / filename, dpi=150)
        plt.close(fig)
    return {"frequency_windows": len(data["edges"]) - 1, "full_sources": int(data["n_catalog"]),
            "snr_selected_sources": int(data["n_loud"]), "initial_candidates": int(counts[0]),
            "iter1_sources": int(counts[1]), "completed_rounds": len(rounds),
            "cumulative_subtracted": int(counts[1:].sum()), "newly_subtracted": counts[1:].tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/upstream.example.json"))
    parser.add_argument("--profile", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--output-dir", type=Path, help="Override paths.runs_root/profile")
    parser.add_argument("--device", choices=("cpu", "gpu"), help="Override the configured backend")
    parser.add_argument("--stage", choices=("all", "generate", "finish"), default="all")
    args = parser.parse_args()
    config = load_config(args.config, args.profile)
    if args.device is not None:
        config["use_gpu"] = args.device == "gpu"
    run_dir = (args.output_dir or Path(config["paths"]["runs_root"]) / args.profile).resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("tdcii")
    if args.stage != "finish":
        generate(run_dir, config, log)
    if args.stage != "generate":
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        stats = json.loads((run_dir / "generation.json").read_text(encoding="utf-8"))
        # Use the saved run configuration even when finishing from another shell.
        counts = subtract(run_dir, config, log)
        stats.update(make_figures(run_dir, config, counts))
        write_json(run_dir / "run_summary.json", stats)
        log.info("Run complete at %s: %s", run_dir, stats)


if __name__ == "__main__":
    main()
