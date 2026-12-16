"""05. PET's octet staircase is the real one: PET against matched-convention DFT on the same frames.

DFT (dft/dft_staircase.json, made by running dft/u1_dft_matched.py, dft/u1c_retry.py and dft/u1d_far_fallback.py from dft/):
r2SCAN (PET-MAD's functional), def2-TZVP, spin-restricted (ROKS for odd electron counts) with Fermi smearing 0.002 Ha;
the hydride frames X H_k,
k = 1..5, X-H 1.10 A (row 2) / 1.45 A (row 3), the k-th H on r = 0.8..2.0 A by 0.1 plus 4.5 A: exactly experiment 03's
frames and grid. Seven far points with two open-shell fragments use separated fragments (flag far_from_fragments).
PET: the clean staircase of results/03_steering_pet-mad-s-v1.6.0.json.
Step at capacity: B(cap) - B(cap + 1).

usage: python experiments/05_dft.py"""
import os, json
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ROW2 = ['Li', 'Be', 'B', 'C', 'N', 'O', 'F']; ROW3 = ['Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl']
CAP = {X: min(i + 1, 7 - i) for row in (ROW2, ROW3) for i, X in enumerate(row)}
dft = json.load(open(os.path.join(ROOT, 'dft', 'dft_staircase.json')))
pet = json.load(open(os.path.join(ROOT, 'results', '03_steering_pet-mad-s-v1.6.0.json')))['elements']
res = dict(elements={}); err_in, err_out = [], []
for X in ROW2 + ROW3:
    c = CAP[X]; D = np.array([dft[f'A:{X}H{k}']['B'] for k in range(1, 6)]); P = np.array(pet[X]['staircases']['clean'][:5])
    res['elements'][X] = dict(capacity=c, dft=D.tolist(), pet=P.tolist(), dft_step=float(D[c - 1] - D[c]), pet_step=float(P[c - 1] - P[c]),
                              far_from_fragments=[k for k in range(1, 6) if dft[f'A:{X}H{k}'].get('far_from_fragments')])
    err_in += list(np.abs(P[:c] - D[:c])); err_out += list(np.abs(P[c:] - D[c:]))
e = res['elements']
res.update(dft_steps_ge_1=int(sum(v['dft_step'] >= 1 for v in e.values())), pet_steps_ge_1=int(sum(v['pet_step'] >= 1 for v in e.values())),
           mae_k_le_cap=float(np.mean(err_in)), mae_k_gt_cap=float(np.mean(err_out)), cells_k_le_cap=len(err_in))
res['max_abs_err_k_le_cap'] = float(np.max(err_in)); res['max_abs_err_k_gt_cap'] = float(np.max(err_out))
json.dump(res, open(os.path.join(ROOT, 'results', '05_dft.json'), 'w'), indent=1)
for X, v in e.items(): print(f"{X}: step DFT {v['dft_step']:.2f} PET {v['pet_step']:.2f} | DFT {' '.join(f'{x:.2f}' for x in v['dft'])} | PET {' '.join(f'{x:.2f}' for x in v['pet'])}")
print(json.dumps({k: v for k, v in res.items() if k != 'elements'}))
