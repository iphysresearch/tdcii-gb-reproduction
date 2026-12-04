"""Build portable figure inputs from a TDC catalog and one gwg output directory."""

import argparse
from pathlib import Path

import numpy as np

from .analysis import frequency_counts, iteration_counts, write_iteration_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path, help="GB_Catalog_Alternative.npy")
    parser.add_argument("--snr-h5", required=True, type=Path, help="gwg out_data.h5")
    parser.add_argument("--iter-dir", required=True, type=Path, help="Directory with subtracted_cat_iter*.npy")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--through", type=int, default=100)
    parser.add_argument("--t-obs-s", type=float, default=31558140)
    parser.add_argument("--cadence-s", type=float, default=5)
    parser.add_argument("--snr-min", type=float, default=7)
    parser.add_argument("--trusted-object-npy", action="store_true",
                        help="Allow pickled fields in Iter1 only if you trust this input file")
    args = parser.parse_args()
    counts = iteration_counts(args.iter_dir, through=args.through)
    data = frequency_counts(args.catalog, args.snr_h5, args.iter_dir / "subtracted_cat_iter1.npy",
                            t_obs_s=args.t_obs_s, cadence_s=args.cadence_s, snr_min=args.snr_min,
                            trusted_object_npy=args.trusted_object_npy)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir / "frequency_counts.npz", **data)
    write_iteration_csv(args.out_dir / "iteration_counts.csv", counts)
    print(f"{len(data['edges']) - 1:,} windows, {data['n_loaded']:,} HDF5 rows, "
          f"{data['n_resolved']:,} Iter1 sources, {counts[1:].sum():,} cumulative through {args.through}")


if __name__ == "__main__":
    main()
