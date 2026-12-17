# Environment

Results were made on an NVIDIA RTX 4060 laptop GPU (8 GB) under Windows 11. Experiment 05 ran on the CPU.

| | Python | torch | numpy | other |
|---|---|---|---|---|
| experiments 01 to 04 | 3.13.5 | 2.6.0+cu124 | 2.2.6 | pyarrow 21.0.0 |
| experiment 05, the official code | 3.12.13 | 2.14.1 | 2.5.5 | metatrain 2026.4.1, metatomic-torch 0.1.19, metatensor-torch 0.10.9, ase 3.30.0 |

```bash
pip install torch numpy pyarrow                # 01 to 04, and edit.py
pip install metatrain metatomic-torch ase      # 05
```

`fetch.py` downloads the files below and checks their hashes.

| File | Source | sha256 |
|---|---|---|
| `checkpoints/pet-omat-xs-v1.0.0.ckpt` | Hugging Face `lab-cosmo/upet` | `64235c15…c582299` |
| `data/mad-test-mad-settings.xyz` | Hugging Face `lab-cosmo/pet-mad` | `dce3ac7a…e4e913dc` |
| `data/matpes-pbe-validation.parquet` | Hugging Face `materialyze/matpes` | `b07ba9e0…ffd20a436` |
| `data/matpes-pbe-test.parquet` | Hugging Face `materialyze/matpes` | `a9417b69…f6935d10` |

`data/pbe_oxygen_on_metals.json` is in the repo. It holds one PBE energy per metal, read from the vector figures of [arXiv 2601.21056](https://arxiv.org/abs/2601.21056).
