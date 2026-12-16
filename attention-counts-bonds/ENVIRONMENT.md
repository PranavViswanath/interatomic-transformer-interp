# Environment

Every result in `results/` was produced on one NVIDIA GB10 (DGX Spark) with:

| Package | Version |
|---|---|
| Python | 3.11.16 |
| torch | 2.13.0+cu130 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.1 |
| ase | 3.29.0 |
| metatrain | 2026.4.1 |
| metatomic-torch | 0.1.19 |
| upet | 0.3.1 |
| pyscf (DFT only) | 2.14.0 |

## Checkpoints

| File | sha256 | Source |
|---|---|---|
| `pet-mad-s-v1.6.0.ckpt` | `3f52e97c459b2a28a94fc49b8a2f9a92551231a0ea4f5b5db2396f12d8ffa1e9` | Hugging Face `lab-cosmo/upet` |
| `pet-mad-xs-v1.6.0.ckpt` | `d38a16b115f6f1f5a8e9d0f0aeed22272eea7f26b3773d46b052c970f58853a8` | Hugging Face `lab-cosmo/upet` |
| `pet-untrained-s-seed{1,2,3}.ckpt` | built by `experiments/make_untrained.py` | PET-MAD-S architecture, PyTorch default initialisation |

## Data

`data/mad-test-mad-settings.xyz`: the MAD test set in MAD settings, 1,562 structures in 21 subsets, from Hugging Face
`lab-cosmo/pet-mad` (`benchmarks/`). Experiment 01 uses its molecular subsets.
