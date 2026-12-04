"""GBGPU's numerical-orbit TDI interface and frequency-domain SNR."""

import numpy as np

CHANNELS = ("A", "E", "T")
WAVEFORM_FIELDS = (
    "Amplitude", "Frequency", "FrequencyDerivative", "InitialPhase",
    "Inclination", "Polarization", "EclipticLongitude", "EclipticLatitude",
)


def to_numpy(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def batch_slices(length, batch_size):
    """Split a frequency-sorted catalog into near-equal waveform batches."""
    number = max(1, length // batch_size)
    small, remainder = divmod(length, number)
    start = 0
    for i in range(number):
        stop = start + small + (i < remainder)
        yield slice(start, stop)
        start = stop


def generate_template(waveform, catalog, *, duration_s, cadence_s, oversample):
    # The experiment uses a zero second frequency derivative in the waveform.
    parameters = [catalog[name] for name in WAVEFORM_FIELDS]
    parameters.insert(3, np.zeros(len(catalog)))
    waveform.run_wave(*parameters, T=duration_s, dt=cadence_s, tdi2=True, oversample=oversample)
    return to_numpy(waveform.freqs), (waveform.X, waveform.Y, waveform.Z)


def xyz_to_aet(xyz):
    x, y, z = xyz
    return (z - x) / np.sqrt(2), (x - 2 * y + z) / np.sqrt(6), (x + y + z) / np.sqrt(3)


def interpolate_psd(instrument, grid):
    return {channel: np.interp(grid, instrument["f"], instrument[channel]) for channel in CHANNELS}


def matched_snr2(frequencies, aet, psd, grid, xp):
    """Return 4 Δf times the noise-weighted power, summed over A/E/T."""
    starts = np.searchsorted(grid, frequencies[:, 0])
    indices = xp.asarray(starts[:, None] + np.arange(frequencies.shape[1]))
    inside = (indices < len(grid)) & xp.asarray(frequencies > 0)
    indices = xp.minimum(indices, len(grid) - 1)
    power = xp.zeros(len(frequencies))
    for channel, signal in zip(CHANNELS, aet):
        noise = xp.abs(xp.asarray(psd[channel])[indices])
        valid = inside & (noise > 0)
        power += xp.sum(xp.where(valid, xp.abs(signal)**2 / xp.where(valid, noise, 1), 0), axis=1)
    return to_numpy(power) * (4 * np.abs(frequencies[:, 1] - frequencies[:, 0]))
