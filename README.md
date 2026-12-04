# Taiji Data Challenge II 1.1 Galactic Binary Reproduction

[简体中文](README.zh-CN.md)

Reproduce two diagnostics for Galactic binaries in the Taiji Data Challenge II 1.1 training set. The first compares source counts in adaptive frequency windows. The second tracks how many sources are subtracted as the residual noise estimate is updated. The notebook redraws the saved full-run results on CPU, and the upstream workflow generates both figures from the raw injection catalog.

## Run the notebook

From the repository root, use Python 3.12 for the lightweight notebook environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab notebooks/TDCII_GB_reproduction.ipynb
```

In JupyterLab, select **Run All Cells** to redraw the saved full run. Point `UPSTREAM_RUN_DIR` at a completed upstream run to plot your own results, or set it to `REPO / "examples/demo"` for synthetic data. For a remote server, launch Jupyter bound to `127.0.0.1` and forward its port over SSH. [Notebook](notebooks/TDCII_GB_reproduction.ipynb) · [Full-run results](examples/full/) · [Synthetic demo](examples/demo/)

## What the figures measure

1. **Adaptive frequency windows.** The three series share the same bin edges. Blue counts all injected sources. Green counts sources with instrument-noise SNR ≥ 7, implemented as `snr2 >= 49` because the table stores the squared SNR. Red counts sources actually subtracted in iteration 1. The bin width accounts for frequency-dependent broadening and the drift over the observing span. Coverage at 10 mHz is measured by matching individual injected and subtracted frequencies above the same cutoff.

   ![Full-run counts per adaptive frequency window for injected sources, sources with SNR ≥ 7, and iteration 1 subtractions](examples/full/results/01_frequency_windows.png)

2. **Cumulative subtraction.** The dashed horizontal line shows the size of the candidate pool at iteration 0. The curve adds only newly subtracted sources from iteration 1 onward. After each subtraction, the residual A/E/T spectra update the noise estimate used to select the next sources.

   ![Full-run cumulative subtraction curve reaching 19,025 sources by round 53](examples/full/results/02_cumulative_subtraction.png)

The calculation uses fixed waveform parameters from the injection catalog. In these figures, a source is resolved when its catalog template passes the threshold and is subtracted. The counts describe recovery in this catalog-conditioned experiment.

The historical frequency-window code applied `snr2 >= 7`, a cutoff of SNR ≥ √7. The bundled full-run counts use SNR ≥ 7 as stated in the legend.

## Regenerate from the raw catalog

Obtain `ComponentParameters.zip` from the TDC II training-set release and extract `ComponentParameters/TDCII1.1/GB_Catalog_Alternative.npy`. Place it at `local_data/GB_Catalog_Alternative.npy` to use the example config as written. The full input is a nine-column NumPy array with 45,798,127 rows, approximately 3.1 GiB. Column index 1 is the starting frequency in Hz. The raw catalog and generated multi-gigabyte HDF5 are external to the repository. [CC BY 4.0 training-set record](https://doi.org/10.5281/zenodo.17538642) · [File checksums and attribution](docs/THIRD_PARTY.md#tdc-ii-training-data-and-example-results)

Set up the separate Linux environment for waveform synthesis and subtraction.

```bash
conda env create -f environment-upstream.yml
conda activate tdcii-upstream
python -m pip install -e .
bash scripts/setup_upstream.sh
cp configs/upstream.example.json configs/upstream.local.json
```

Set `paths.catalog` in `configs/upstream.local.json` if you extracted the file to a different location. Point `paths.runs_root` at a disk with room for the HDF5 and other outputs. The pinned simulator, numerical orbit and waveform dependencies are documented with their source revisions. [Third-party components](docs/THIRD_PARTY.md)

Use the real-catalog pilot to check the pipeline. It selects 20,000 entries with extra coverage at high frequencies, uses eight days of observations sampled every five seconds, and runs at most ten subtraction rounds.

```bash
tdcii-run --config configs/upstream.local.json --profile pilot --device cpu
```

For the full profile, use an NVIDIA GPU with a CUDA 12 Toolkit that includes `nvcc`. Set `CUDAHOME` to the toolkit installation on your server.

```bash
python -m pip install cupy-cuda12x==13.6.0
CUDAHOME=/usr/local/cuda bash scripts/setup_upstream.sh
tdcii-run --config configs/upstream.local.json --profile full --device gpu
```

The full profile uses 31,558,140 seconds and a five-second cadence. It simulates acceleration and readout noise on the Taiji orbit to obtain the A/E/T instrument power spectral densities, synthesizes and sums the catalog waveforms, and writes the combined GB signal and instrument-noise SNR² per source to `out_data.h5`. The subtraction stage estimates the residual PSD, applies the same SNR threshold, and records each round. The validated HDF5 was 4.36 GiB.

Use `--output-dir /path/to/run` to choose a run directory. To split a long job, run `--stage generate` and then `--stage finish` with the same output directory. A completed run includes `instrument_psd.npz`, `out_data.h5`, `iterations/`, `frequency_counts.npz`, `iteration_counts.csv`, `run_summary.json`, and both plots under `results/`.

### Plot an existing run

To reduce existing raw files to portable plot inputs, pass artifacts from the same run to `tdcii-snapshot`. Set `--through` to the final recorded round. The example uses an object-typed catalog saved by a trusted run.

```bash
tdcii-snapshot \
  --catalog /path/to/GB_Catalog_Alternative.npy \
  --snr-h5 /path/to/run/out_data.h5 \
  --iter-dir /path/to/run/iterations \
  --through 53 --out-dir /path/to/snapshot --trusted-object-npy
```

The command writes `frequency_counts.npz` and `iteration_counts.csv` for the plotting functions. The notebook’s run-directory setting also reads the configuration and summary emitted by `tdcii-run`. The `--trusted-object-npy` switch enables pickle loading for legacy catalogs with object fields. Use it only for files whose origin you trust. [Plotting functions](src/tdcii_gb/analysis.py)

## Full reference run

| Measurement | Result |
| --- | ---: |
| Injected sources and finite SNR² values | 45,798,127 |
| A/E/T frequency bins | 3,155,815 |
| Sources with instrument-noise SNR ≥ 7 | 99,586 |
| Initial subtraction candidates | 101,869 |
| Sources subtracted in iteration 1 | 7,729 |
| Sources subtracted by iteration 53 | 19,025 |
| Injected sources matched in iteration 1 at f₀ ≥ 10 mHz | 995 / 995 |

The source research workflow produced this reference on an NVIDIA RTX A6000 with seed `2026`. With its saved instrument PSD, this repository regenerated the full HDF5 from the raw catalog and reproduced all frequency counts and all 54 iteration catalogs (initial candidates plus 53 rounds) exactly. Round 53 added zero sources and met the stopping criterion. The historical screenshots came from earlier runs with an unrecorded noise seed.

[Per-round CSV](examples/full/iteration_counts.csv) · [Validation summary](examples/full/validation.json)

## Repository layout

| Path | Purpose |
| --- | --- |
| [notebooks/](notebooks/) | Student notebook and explanations for both diagnostics |
| [src/tdcii_gb/](src/tdcii_gb/) | Catalog processing, upstream orchestration, statistics, and plotting |
| [configs/](configs/) | Example paths and pilot/full settings |
| [examples/demo/](examples/demo/) | Small synthetic example for CPU plotting |
| [examples/full/](examples/full/) | Saved counts and figures from the full reference run |
| [LICENSE](LICENSE) | Project license |
| [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) | Upstream provenance and license notices |

## Maintenance checks

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The CPU checks exercise the SNR rule, bin boundaries, round numbering, duplicate-free subtraction and the committed reference counts. The same checks run on GitHub for pushes and pull requests. To regenerate the synthetic example, run `python scripts/make_demo.py`. Keep local paths in the ignored `configs/upstream.local.json`.
