"""Build a frequency-domain signal and SNR catalog from raw TDC II input."""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.lib.recfunctions import append_fields
from tqdm import tqdm

from .catalog_io import write_input_h5
from .waveforms import CHANNELS, batch_slices, generate_template, interpolate_psd, matched_snr2, xyz_to_aet

logger = logging.getLogger(__name__)


# TDC II columns are A, f0, fdot0, fddot0, inclination, phase0, longitude,
# latitude, psi. Only the waveform inputs are named here.
FIELD_COLUMNS = (
    ("Amplitude", 0),
    ("EclipticLatitude", 7),
    ("EclipticLongitude", 6),
    ("Frequency", 1),
    ("FrequencyDerivative", 2),
    ("Inclination", 4),
    ("InitialPhase", 5),
    ("Polarization", 8),
)
CATALOG_DTYPE = np.dtype(
    [("Name", "<U24")] + [(field, "<f8") for field, _ in FIELD_COLUMNS]
)


def read_catalog(catalog_path, max_sources=None, *, truth_subset_path=None):
    """Build the frequency-sorted recarray used by the original notebook.

    A limited run retains source names from the full sorted catalog and
    deliberately overrepresents the highest-frequency one percent.
    """
    raw = np.load(catalog_path, mmap_mode="r", allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != 9 or raw.shape[0] == 0:
        raise ValueError("Expected a nonempty TDC GB catalog with 9 columns")
    if not np.issubdtype(raw.dtype, np.floating):
        raise ValueError("Expected a floating-point TDC GB catalog")
    size = len(raw)
    logger.info("Sorting %s TDC catalog rows by frequency", f"{size:,}")
    order = np.argsort(raw[:, 1])
    ranks = None
    if max_sources is not None:
        if max_sources < 1:
            raise ValueError("max_sources must be positive")
        if max_sources < size:
            tail_start = min(size - 1, 99 * size // 100)
            n_tail = min(size - tail_start, max(1, max_sources // 2))
            n_body = min(tail_start, max_sources - n_tail)
            n_tail = max_sources - n_body
            ranks = np.concatenate((
                np.linspace(0, tail_start - 1, num=n_body, dtype=np.int64),
                np.linspace(size - 1 if n_tail == 1 else tail_start,
                            size - 1, num=n_tail, dtype=np.int64),
            ))
            size = max_sources

    truth_subset = None
    if truth_subset_path is not None:
        truth_subset_path = Path(truth_subset_path)
        if truth_subset_path.resolve() == Path(catalog_path).resolve():
            raise ValueError("The selected truth subset must be separate from the raw catalog")
        truth_subset = np.empty((size, raw.shape[1]), dtype=raw.dtype)

    logger.info("Building the parameter catalog with %s selected rows", f"{size:,}")
    catalog = np.recarray(size, dtype=CATALOG_DTYPE)
    for start in range(0, size, 100_000):
        rows = slice(start, min(start + 100_000, size))
        block_ranks = ranks[rows] if ranks is not None else np.arange(rows.start, rows.stop)
        block = raw[order[block_ranks]]
        catalog["Name"][rows] = [f"source {rank + 1}" for rank in block_ranks]
        for name, column in FIELD_COLUMNS:
            catalog[name][rows] = block[:, column]
        if truth_subset is not None:
            truth_subset[rows] = block
    if truth_subset is not None:
        truth_subset_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=truth_subset_path.parent, suffix=".npy", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                np.save(temporary, truth_subset, allow_pickle=False)
                temporary.close()
                temporary_path.replace(truth_subset_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        logger.info("Saved the %s selected raw TDC rows to %s", f"{size:,}", truth_subset_path)
    return catalog


def generate_inputs(catalog_path, output_path, *, waveform, noise, duration,
                    cadence, max_sources=None, batch_size=5000,
                    oversample=1, truth_subset_path=None):
    """Synthesize the GB-only signal and write the fixed-format HDF5."""
    if not np.isfinite([duration, cadence]).all() or not duration > cadence > 0:
        raise ValueError("Expected finite duration > cadence > 0")
    if batch_size < 1 or oversample < 1:
        raise ValueError("batch_size and oversample must be positive")
    output_path = Path(output_path)
    if output_path.resolve() == Path(catalog_path).resolve():
        raise ValueError("The output must be separate from the raw catalog")
    if truth_subset_path is not None and Path(truth_subset_path).resolve() == output_path.resolve():
        raise ValueError("The truth subset must be separate from the HDF5 output")
    catalog = read_catalog(catalog_path, max_sources, truth_subset_path=truth_subset_path)
    n_input = len(catalog)
    logger.info("Generating TDI and instrumental SNR for %s sources in batches of about %s",
                f"{n_input:,}", f"{batch_size:,}")
    tdi, with_snr, failed = synthesize(
        catalog, noise, waveform, duration=duration, cadence=cadence,
        oversample=oversample, batch_size=batch_size,
    )
    del catalog
    n_failed = int(np.count_nonzero(failed))
    if len(with_snr) == 0 or len(with_snr) + n_failed != n_input:
        raise ValueError("Synthesis returned inconsistent or empty catalog data")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing %s accepted sources and A/E/T to %s", f"{len(with_snr):,}", output_path)
    write_input_h5(output_path, with_snr, tdi)
    return {
        "input_sources": n_input,
        "written_sources": len(with_snr),
        "failed_sources": n_failed,
        "finite_snr2": int(np.count_nonzero(np.isfinite(with_snr["snr2"]))),
    }


# Use one launch for all XYZ additions, including overlapping templates.
_SCATTER_XYZ = r"""
extern "C" __global__
void scatter_xyz(const long long* starts, const bool* valid,
                 const double* X, const double* Y, const double* Z,
                 double* sum_X, double* sum_Y, double* sum_Z,
                 const long long n, const int width) {
    const long long pos = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= n || !valid[pos / width]) return;
    const long long target = 2 * (starts[pos / width] + pos % width);
    atomicAdd(sum_X + target, X[2 * pos]);
    atomicAdd(sum_X + target + 1, X[2 * pos + 1]);
    atomicAdd(sum_Y + target, Y[2 * pos]);
    atomicAdd(sum_Y + target + 1, Y[2 * pos + 1]);
    atomicAdd(sum_Z + target, Z[2 * pos]);
    atomicAdd(sum_Z + target + 1, Z[2 * pos + 1]);
}
"""


def synthesize(catalog, noise, waveform, *, duration, cadence, oversample, batch_size):
    """Accumulate XYZ templates on the FFT grid, then transform the total to A/E/T."""
    xp = waveform.xp
    use_gpu = xp is not np
    if use_gpu:
        scatter = xp.RawKernel(_SCATTER_XYZ, "scatter_xyz")

    nfft = int(duration / cadence) // 2 + 1
    frequency = (1 / duration) * np.arange(nfft)
    psd = {channel: xp.asarray(values) for channel, values in interpolate_psd(noise, frequency).items()}
    num_sources = len(catalog)
    failed = np.zeros(num_sources, dtype=bool)
    snr2 = np.empty(num_sources)
    sums = [xp.zeros(nfft, dtype=xp.complex128) for _ in range(3)]

    batches = batch_slices(num_sources, batch_size)
    for rows in tqdm(batches, total=max(1, num_sources // batch_size), desc="GBGPU synthesis"):
        f, xyz = generate_template(
            waveform, catalog[rows], duration_s=duration, cadence_s=cadence, oversample=oversample,
        )
        snr2[rows] = matched_snr2(f, xyz_to_aet(xyz), psd, frequency, xp)
        starts = np.searchsorted(frequency, f[:, 0])
        width = f.shape[1]
        valid = starts + width <= nfft
        failed[rows] = ~valid
        if use_gpu:
            size = f.size
            scatter(
                ((size + 255) // 256,), (256,),
                (xp.asarray(starts, dtype=xp.int64), xp.asarray(valid),
                 *(xp.ascontiguousarray(channel, dtype=xp.complex128) for channel in xyz),
                 *sums, np.int64(size), np.int32(width)),
            )
        else:
            indices = starts[valid, None] + np.arange(width)
            for total, batch_channel in zip(sums, xyz):
                np.add.at(total, indices, batch_channel[valid])

    if use_gpu:
        sums = [xp.asnumpy(channel) for channel in sums]
    tdi = {"f": frequency, **dict(zip(CHANNELS, xyz_to_aet(sums)))}
    with_snr = append_fields(catalog, ["snr2"], [snr2], usemask=False)
    if np.any(failed):
        with_snr = with_snr[~failed]
    return tdi, with_snr, failed
