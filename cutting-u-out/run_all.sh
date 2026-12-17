#!/usr/bin/env bash
# Reproduce every number. A bit over an hour on an 8 GB laptop GPU, nearly all of it in 02_motion.
set -euo pipefail
cd "$(dirname "$0")"
python fetch.py
python experiments/01_find.py
python experiments/02_motion.py
python experiments/03_real_oxides.py
python experiments/04_everything_else.py
python experiments/05_official.py     # needs metatrain, see ENVIRONMENT.md
python check.py                       # every number in README.md and docs/index.html against results/
