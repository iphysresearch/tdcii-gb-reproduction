"""Create a synthetic plotting example without the TDC or waveform dependencies."""

import json
from pathlib import Path

import numpy as np

from tdcii_gb.analysis import count_matches, frequency_edges, write_iteration_csv


def main():
    output = Path(__file__).resolve().parents[1] / "examples" / "demo"
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    catalog = 5e-5 * np.exp(rng.power(.45, size=15_000) * np.log(800))
    loud = catalog[rng.random(len(catalog)) < np.minimum(1, catalog / .01)]
    resolved = loud[rng.random(len(loud)) < np.minimum(1, loud / .015)]
    t_obs_s, cadence_s = 31_558_140, 5
    edges = frequency_edges(float(catalog.min()), .5 / cadence_s, t_obs_s)
    cutoffs = np.array([.008, .01, .02, .03])
    tallies = []
    for cutoff in cutoffs:
        a, g, r = (group[group >= cutoff] for group in (catalog, loud, resolved))
        tallies.append([len(a), len(g), len(r), count_matches(a, r)])
    np.savez_compressed(
        output / "frequency_counts.npz", edges=edges,
        all_counts=np.histogram(catalog, edges)[0], loud_counts=np.histogram(loud, edges)[0],
        resolved_counts=np.histogram(resolved, edges)[0], tail_hz=cutoffs,
        tail_counts=np.asarray(tallies), n_catalog=len(catalog), n_loaded=len(catalog),
        n_loud=len(loud), n_resolved=len(resolved), t_obs_s=t_obs_s, cadence_s=cadence_s, snr_min=7,
    )
    counts = [len(loud), len(resolved), 123, 64, 22, 8, 0]
    write_iteration_csv(output / "iteration_counts.csv", counts)
    metadata = {"profile": "synthetic", "t_obs_s": t_obs_s, "cadence_s": cadence_s, "seed": 2026}
    result = {"written_sources": len(catalog), "completed_rounds": len(counts) - 1,
              "cumulative_subtracted": sum(counts[1:]), "iter1_sources": len(resolved)}
    for name, contents in (("run_config.json", metadata), ("run_summary.json", result)):
        (output / name).write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
