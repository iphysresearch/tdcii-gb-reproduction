"""Iterative removal of resolvable Galactic binaries from Fourier-domain TDI."""

from pathlib import Path

import numpy as np

from .running_median import running_median
from .waveforms import (
    CHANNELS,
    batch_slices,
    generate_template,
    interpolate_psd,
    matched_snr2,
    to_numpy,
    xyz_to_aet,
)


# The reference normalization converts the finite-sample periodogram median
# to the PSD scale used in the matched-filter inner product.
MEDIAN_TO_PSD = 1.0 / 0.7023319615912207


def confusion_psd(residual, instrumental, spacing, width):
    """Estimate the total noise PSD from the instrumental and foreground terms."""
    return {
        channel: instrumental[channel] + MEDIAN_TO_PSD * running_median(
            2.0 * spacing * np.abs(residual[channel]) ** 2, width
        )
        for channel in CHANNELS
    }


def select_round(candidates, waveform, psd, grid, threshold, config):
    """Classify the round's sources against a single PSD and sum their templates."""
    xp = waveform.xp
    remove = np.zeros(len(candidates), dtype=bool)
    subtraction = {channel: np.zeros(grid.size, dtype=complex) for channel in CHANNELS}
    if len(candidates) == 0:
        return remove, subtraction
    for rows in batch_slices(len(candidates), config["wave_batch_size"]):
        frequencies, xyz = generate_template(
            waveform, candidates[rows], duration_s=config["duration_s"],
            cadence_s=config["cadence_s"], oversample=config["oversample"],
        )
        aet = xyz_to_aet(xyz)
        snr2 = matched_snr2(frequencies, aet, psd, grid, xp)
        first = np.searchsorted(grid, frequencies[:, 0])
        width = frequencies.shape[1]
        selected = (snr2 > threshold) & (first + width <= grid.size)
        remove[rows] = selected
        if selected.any():
            bins = first[selected, np.newaxis] + np.arange(width)
            for channel, template in zip(CHANNELS, aet):
                np.add.at(subtraction[channel], bins, to_numpy(template[selected]))
    return remove, subtraction


def subtract_sources(catalog, tdi, instrument, waveform, *, config, directory, logger):
    """Write initial candidates and disjoint round catalogs, returning row counts.

    Iteration 0 uses the instrumental SNR safety margin. Each later pass
    subtracts candidates above the configured SNR using the latest total PSD.
    A final zero-removal pass is retained when reached.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.glob("subtracted_cat_iter*.npy")):
        raise FileExistsError(f"Iteration catalogs already exist in {directory}")

    grid = np.asarray(tdi["f"]).real
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.isfinite(grid)):
        raise ValueError("TDI needs a finite one-dimensional frequency grid")
    spacing = grid[1] - grid[0]
    if spacing <= 0 or not np.allclose(np.diff(grid), spacing, rtol=1e-7, atol=0):
        raise ValueError("TDI needs a uniformly spaced, increasing frequency grid")
    residual = {channel: np.array(tdi[channel], dtype=complex) for channel in CHANNELS}
    if any(signal.shape != grid.shape for signal in residual.values()):
        raise ValueError("A/E/T spectra must have the same shape as the frequency grid")

    threshold = config["snr_min"] ** 2
    candidates = catalog[catalog["snr2"] > config["kappa"] * threshold]
    counts = [len(candidates)]
    np.save(directory / "subtracted_cat_iter0.npy", candidates)
    logger.info("Selected %s of %s sources for iterative subtraction",
                f"{counts[0]:,}", f"{len(catalog):,}")

    instrumental = interpolate_psd(instrument, grid)
    psd = confusion_psd(residual, instrumental, spacing, config["median_bins"])
    for iteration in range(1, config["max_iterations"] + 1):
        selected, subtraction = select_round(candidates, waveform, psd, grid, threshold, config)
        recovered = candidates[selected]
        counts.append(len(recovered))
        np.save(directory / f"subtracted_cat_iter{iteration}.npy", recovered)
        logger.info("Iteration %d: subtracted %s sources", iteration, f"{len(recovered):,}")
        if len(recovered) == 0 or len(recovered) == len(candidates):
            break

        for channel in CHANNELS:
            residual[channel] -= subtraction[channel]
        updated = confusion_psd(residual, instrumental, spacing, config["median_bins"])
        if all(np.all(np.abs(updated[channel] - psd[channel]) / psd[channel] <= config["tolerance"])
               for channel in ("A", "E")):
            break
        psd = updated
        candidates = candidates[~selected]
    return np.asarray(counts, dtype=np.int64)
