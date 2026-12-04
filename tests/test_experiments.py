import logging
from pathlib import Path

import h5py
import numpy as np
import pytest

from tdcii_gb.analysis import frequency_counts, iteration_counts, read_frequency_snapshot
from tdcii_gb.catalog import CATALOG_DTYPE
from tdcii_gb.subtraction import subtract_sources
from tdcii_gb.waveforms import matched_snr2


def test_frequency_counts_uses_snr_squared_and_includes_nyquist(tmp_path):
    frequencies = np.array([.001, .002, .003, .005, .01, .1, .12])
    catalog = np.zeros((len(frequencies), 9))
    catalog[:, 1] = frequencies
    np.save(tmp_path / "catalog.npy", catalog)

    with h5py.File(tmp_path / "input.h5", "w") as hdf:
        group = hdf.create_group("cat")
        group["block1_items"] = [b"snr2", b"Frequency"]
        group["block1_values"] = np.column_stack((
            [6, 7, 48.9, 49, 100, 10, 100], frequencies,
        ))

    resolved = np.array([(.005,), (.01,), (.1,)], dtype=[("Frequency", float)])
    np.save(tmp_path / "iter1.npy", resolved)
    data = frequency_counts(tmp_path / "catalog.npy", tmp_path / "input.h5",
                            tmp_path / "iter1.npy", tail_hz=(.005, .01), chunk_rows=2)
    assert data["all_counts"].sum() == 6
    assert data["loud_counts"].sum() == 2
    assert data["resolved_counts"].sum() == 3
    np.testing.assert_array_equal(data["tail_counts"], [[3, 2, 3, 3], [2, 1, 2, 2]])


def test_iteration_counts_preserve_zero_round_and_reject_gaps(tmp_path):
    for i, n in enumerate((4, 2, 0)):
        np.save(tmp_path / f"subtracted_cat_iter{i}.npy", np.ones(n))
    np.testing.assert_array_equal(iteration_counts(tmp_path, 2), [4, 2, 0])
    (tmp_path / "subtracted_cat_iter1.npy").unlink()
    with pytest.raises(FileNotFoundError, match="iteration 1"):
        iteration_counts(tmp_path, 2)


def test_snr_uses_grid_and_excludes_dc():
    grid = np.arange(4.)
    frequencies = np.array([[0., 1.]])
    channels = (np.array([[10., 2.]]), np.array([[1., 0.]]), np.zeros((1, 2)))
    psd = {channel: np.full(4, 2.) for channel in "AET"}
    np.testing.assert_allclose(matched_snr2(frequencies, channels, psd, grid, np), [8.])


def test_subtraction_writes_each_source_at_most_once(tmp_path):
    class TwoBinTemplate:
        xp = np

        def run_wave(self, amplitude, frequency, *args, **kwargs):
            self.freqs = frequency[:, None] + [0., 1.]
            self.Z = np.stack((amplitude, np.zeros_like(amplitude)), axis=1).astype(complex)
            self.X = self.Y = np.zeros_like(self.Z)

    catalog = np.zeros(2, dtype=CATALOG_DTYPE.descr + [("snr2", float)])
    catalog["Name"] = ["bright", "quiet"]
    catalog["Amplitude"] = [2., .1]
    catalog["Frequency"] = [1., 2.]
    catalog["snr2"] = [16., 5.]
    grid = np.arange(5.)
    tdi = {"f": grid, **{channel: np.zeros(5) for channel in "AET"}}
    instrument = {"f": grid, **{channel: np.ones(5) for channel in "AET"}}
    config = dict(snr_min=2, kappa=.95, tolerance=1e-7, duration_s=1, cadence_s=.1,
                  wave_batch_size=2, oversample=1, median_bins=1, max_iterations=5)
    counts = subtract_sources(catalog, tdi, instrument, TwoBinTemplate(), config=config,
                              directory=tmp_path, logger=logging.getLogger(__name__))
    np.testing.assert_array_equal(counts, [2, 1, 0])
    np.testing.assert_array_equal(
        np.load(tmp_path / "subtracted_cat_iter1.npy", allow_pickle=False)["Name"], ["bright"],
    )


def test_committed_full_snapshot_matches_verified_summary():
    full = Path(__file__).resolve().parents[1] / "examples" / "full"
    counts = iteration_counts(full / "iteration_counts.csv", 53)
    assert (counts[0], counts[1], counts[1:].sum(), counts[-1]) == (101869, 7729, 19025, 0)
    snapshot = read_frequency_snapshot(full / "frequency_counts.npz")
    assert (snapshot["all_counts"].sum(), snapshot["resolved_counts"].sum()) == (45798127, 7729)
    np.testing.assert_array_equal(snapshot["tail_counts"][snapshot["tail_hz"] == .01], [[995] * 4])
