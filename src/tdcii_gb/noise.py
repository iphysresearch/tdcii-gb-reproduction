"""Recreate the instrument PSD used by gwg/gen_connoise.ipynb, cell 7."""

from contextlib import nullcontext
from math import isclose
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def instrument_psd(orbit_dir, *, duration=31_558_140, dt=5.0, workers=1, seed=0):
    """Simulate ACC and RO noise and return one-sided A2/E2/T2 PSDs in Hz⁻¹.

    `orbit_dir` contains the Triangle MicroSateOrbitEclipticTCB ephemerides.
    The returned `f` is the positive, un-interpolated PSD frequency grid.
    A fixed seed gives repeatable new realizations. The historical seed was not saved.
    """
    from Triangle.Constants import F_LASER, L_nominal
    from Triangle.FFTTools import PSD_window
    from Triangle.Interferometer import Interferometers, TPStoTCB
    from Triangle.Noise import InstrumentalPSDs
    from Triangle.Offset import OffsetFunctions
    from Triangle.Orbit import Orbit
    from Triangle.TDI import TDI

    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(duration):
        raise ValueError("dt must be positive and duration must be finite.")
    size = round(duration / dt)
    if size < 204 or not isclose(duration / dt, size, rel_tol=0, abs_tol=1e-9):
        raise ValueError("duration must contain at least 204 whole cadence steps.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    orbit_dir = Path(orbit_dir)
    if not orbit_dir.is_dir():
        raise FileNotFoundError(f"Triangle orbit directory does not exist: {orbit_dir}")

    fsample = 1.0 / dt
    order = 31
    orbit = Orbit(OrbitDir=str(orbit_dir))
    offset = OffsetFunctions(laser_flag=False, clock_flag=False)
    noise_model = InstrumentalPSDs(L=L_nominal)
    with (Pool(processes=workers) if workers > 1 else nullcontext()) as pool:
        # Triangle generates link noises with NumPy's legacy RNG in the parent.
        old_state = np.random.get_state()
        np.random.seed(seed)
        try:
            ifo = Interferometers(
                size=size,
                fsample=fsample,
                time_frame="ProperTime",
                acc_noise=True,
                ro_noise=True,
                laser_noise=False,
                clock_noise=False,
                ob_noise=False,
                bl_noise=False,
                op_noise=False,
                ranging_noise=False,
                modulation_noise=False,
                orbit_class=orbit,
                offset_class=offset,
                noise_class=noise_model,
                order=order,
                pool=pool,
                clean_memory=True,
            )
            ifo.SimulateInterferometers()
        finally:
            np.random.set_state(old_state)
        measurements = ifo.OutputMeasurements(mode="decomposed")
        synchronized = TPStoTCB(measurements, orbit_class=orbit, order=order, pool=pool)
        ifo.clean()
        del ifo, measurements

        tdi = TDI(
            measurements=synchronized,
            delays=synchronized["ltt"],
            fsample=synchronized["fsample"],
            order=order,
        )
        tdi.CalculateXi(doppler=True, pool=pool)
        tdi.CalculateEta(doppler=True)
        tdi.FastMichelson(doppler=True, channel="AET")

    spectra = {}
    for channel in "AET":
        timeseries = tdi.measurements[f"{channel}2"][100:-100] / F_LASER
        frequency, psd = PSD_window(timeseries, fsample=fsample, nbin=1, window_type="hann")
        if not np.all(np.isfinite(psd) & (psd > 0)):
            raise RuntimeError(f"Triangle returned nonfinite or nonpositive PSD bins for {channel}2.")
        spectra[channel] = psd
    spectra["f"] = frequency
    return spectra
