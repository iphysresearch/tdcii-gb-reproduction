"""Read and write the fixed-format HDF5 consumed by the two figures."""

from tempfile import NamedTemporaryFile


def write_input_h5(path, catalog, tdi):
    import pandas as pd

    with NamedTemporaryFile(dir=path.parent, suffix=".h5", delete=False) as temporary:
        staging = path.parent / temporary.name
    try:
        with pd.HDFStore(staging, mode="w") as store:
            store.put("cat", pd.DataFrame.from_records(catalog), format="fixed")
            store.put("tdi", pd.DataFrame(tdi), format="fixed")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def read_input_h5(path):
    """Read a trusted input file produced by this pipeline."""
    import pandas as pd

    with pd.HDFStore(path, mode="r") as store:
        catalog = store["cat"].to_records(index=False)
        tdi = {name: column.to_numpy() for name, column in store["tdi"].items()}
    return catalog, tdi
