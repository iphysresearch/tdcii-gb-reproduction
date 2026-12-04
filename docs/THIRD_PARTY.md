# Third-party software and data

## Bundled software

- **Triangle-Simulator**. `third_party/Triangle-Simulator/` contains the simulator source and the `MicroSateOrbitEclipticTCB` ephemerides used here, from revision `db32682ec361127a40f04cfe678a3ef086afb1a3`. The upstream project is distributed under GPL-3.0. Its original [license](../third_party/Triangle-Simulator/LICENSE) accompanies the files. [Triangle-Simulator project](https://github.com/TriangleDataCenter/Triangle-Simulator)
- **Taiji numerical-orbit GBGPU**. `third_party/GBGPU_numorbit/` is the Triangle-GB adaptation of Michael Katz’s GBGPU, from revision `50bcf66e69963941fc3fe7372753f7167d40f8ee`. The bundled revision supports the numerical Taiji orbit and provides all three Michelson channels. It includes the original [GNU GPL version 3 text](../third_party/GBGPU_numorbit/LICENSE). The separate public GBGPU project and the Triangle-GB adaptation have their own licensing records. [Triangle-GB project](https://github.com/TriangleDataCenter/Triangle-GB), [GBGPU project](https://github.com/lisa-analysis-tools/GBGPU)
- **GBGPU header notices**. `include/global.h` retains the notice for LAL-derived code by Sebastian Khan, Francesco Pannarale and Lionel London under GPL-2.0-or-later. `include/cuda_complex.hpp` is John C. Travers’s adaptation of LLVM libc++. Its MIT and University of Illinois license texts are supplied in [include/LICENSE.TXT](../third_party/GBGPU_numorbit/include/LICENSE.TXT), copied verbatim from upstream blob `14645d080198f399ae541679b46a87582fe40b9f`. [cuda_complex source and license](https://github.com/jtravs/cuda_complex/blob/master/LICENSE.txt)

The project code uses GPL-3.0-only. The bundled source and notices retain their respective terms. The GBGPU build regenerates Cython-generated C++ from the bundled source; generated build artifacts are omitted from the repository.

## Published method

The iterative subtraction follows the idealized known-source method described by Karnesis, Babak, Pieroni, Cornish and Littenberg (2021). It evaluates templates using their simulated parameters and updates the residual noise estimate after each round of subtraction. The published paper and the historical GWG implementation are references for the method and comparison. [Phys. Rev. D 104, 043019](https://doi.org/10.1103/PhysRevD.104.043019), [GWG upstream](https://gitlab.in2p3.fr/Nikos/gwg)

## TDC II training data and example results

The full example uses the Challenge 1.1 galactic-binary catalog from Minghui Du, Peng Xu and Ziren Luo, *Taiji Data Challenge II Training Sets* (2025), distributed under CC BY 4.0. Download `ComponentParameters.zip` from Zenodo record `17538642` and extract `ComponentParameters/TDCII1.1/GB_Catalog_Alternative.npy`. The archive MD5 is `bfcf4249b10d76cdacfd219d29318879`. The SHA-256 of the catalog used for validation is `7b0ee179a7aedb33047180bf1f12806523ef599560b24afa90a35c8ee7953474`. [Training set record](https://zenodo.org/records/17538642), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

`examples/full/` contains aggregate counts and plots from a full reference run on an NVIDIA RTX A6000 with 5 s cadence, 31,558,140 s observation time and noise seed `2026`. The reference run used the earlier research pipeline and processed 45,798,127 catalog rows. It subtracted 7,729 sources in the first round and 19,025 in total, with no new sources in round 53. These aggregate outputs and plots are credited to the training data above and document that run’s configuration and results.
