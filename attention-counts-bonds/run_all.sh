#!/usr/bin/env bash
# Reproduce every result in results/. A few hours on one GPU.
# Needs: checkpoints/pet-mad-s-v1.6.0.ckpt, checkpoints/pet-mad-xs-v1.6.0.ckpt (Hugging Face lab-cosmo/upet) and
# data/mad-test-mad-settings.xyz (Hugging Face lab-cosmo/pet-mad, benchmarks/). See ENVIRONMENT.md for hashes.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4
sha256sum -c checkpoints.sha256
for s in 1 2 3; do python experiments/make_untrained.py $s; done
python experiments/00_verify_replica.py pet-mad-s-v1.6.0
python experiments/00_verify_replica.py pet-mad-xs-v1.6.0
for s in 1 2 3; do python experiments/00_verify_replica.py pet-untrained-s-seed$s --untrained-seed $s; done
for m in pet-mad-s-v1.6.0 pet-untrained-s-seed1 pet-untrained-s-seed2 pet-untrained-s-seed3; do
  PET_CKPT=checkpoints/$m.ckpt python experiments/01_bond_line.py; done
for m in pet-mad-s-v1.6.0 pet-mad-xs-v1.6.0 pet-untrained-s-seed1 pet-untrained-s-seed2 pet-untrained-s-seed3; do
  PET_CKPT=checkpoints/$m.ckpt python experiments/02_turnover.py; done
for m in pet-mad-s-v1.6.0 pet-mad-xs-v1.6.0; do PET_CKPT=checkpoints/$m.ckpt python experiments/03_steering.py; done
PET_CKPT=checkpoints/pet-mad-s-v1.6.0.ckpt python experiments/04_route.py
python experiments/05_dft.py
