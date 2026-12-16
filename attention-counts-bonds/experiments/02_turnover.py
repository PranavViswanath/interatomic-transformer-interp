"""02. The counter comes free with attention; reading it is learned: binding turns over at the octet capacity.

(a) The counter. In the hydride frames X H_k (k = 1..6, row's fixed X-H distance; k = 0 is 0 by definition), the
block-0 share leaving the atom's own token (head mean) rises with k.
(b) The readout. At fixed geometry (frames X H_k, k = 2, 3, 4) every block's centre-row and bond-row shares are set to
ONE row curve (the mean of the row's seven hydride curves) at kappa = 0..6 in steps of 0.25, so every element of a row
receives identical attention. G(kappa) = -dE/dkappa of the frame-mean energy, the energy gained per unit of count;
kappa* = its first + to - crossing, the count past which counting more stops lowering the energy. Octet valence =
min(n, 8 - n).

usage: PET_CKPT=checkpoints/<name>.ckpt python experiments/02_turnover.py"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from acb.core import clean_json, fwd3, xh_graph, DFIX, CAP, ROW2, ROW3, NL, _name
from acb.steer import sf_curves, bonded_tokens, state_at, set_state, first_crossing
torch.set_grad_enabled(False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
KG = np.round(np.arange(0, 6.0001, 0.25), 2); FR = (2, 3, 4)
res = dict(checkpoint=_name, kappa_grid=KG.tolist(), elements={})
for row in (ROW2, ROW3):
    CUR = {X: sf_curves(X) for X in row}
    Cc = np.mean([CUR[X][0] for X in row], 0); Ce = np.mean([CUR[X][1] for X in row], 0)
    for X in row:
        counter = CUR[X][0][0].mean(1)                                    # block-0 head-mean centre-row share, k = 0..6
        E = np.zeros((len(FR), len(KG)))
        for fi, k in enumerate(FR):
            g = xh_graph(X, k, DFIX[X]); B = bonded_tokens(g, list(range(1, k + 1)))
            for c, kap in enumerate(KG): E[fi, c] = float(fwd3(g, amod=set_state(B, state_at(Cc, Ce, kap))))
        Gm = -np.gradient(E.mean(0), KG)
        ks = first_crossing(Gm, KG)
        res['elements'][X] = dict(capacity=CAP[X], counter=counter.tolist(), counter_monotone=bool(np.all(np.diff(counter) > 0)),
                                  kappa_star=ks, kappa_star_per_frame=[first_crossing(-np.gradient(E[f], KG), KG) for f in range(len(FR))],
                                  G=Gm.tolist(), G_abs_max=float(np.abs(Gm).max()))
        print(f"{X}: cap {CAP[X]} kappa* {ks:.2f} |G|max {np.abs(Gm).max():.2f} counter {' '.join(f'{x:.2f}' for x in counter)}", flush=True)
els = res['elements']; ks = np.array([els[X]['kappa_star'] for X in els]); cap = np.array([CAP[X] for X in els])
hit = np.abs(ks - cap) <= 0.5; ok = np.isfinite(ks)
res.update(within_half=int(np.nansum(hit)), monotone=int(sum(e['counter_monotone'] for e in els.values())),
           corr=float(np.corrcoef(ks[ok], cap[ok])[0, 1]) if ok.sum() > 2 else float('nan'),
           median_G_abs_max=float(np.median([e['G_abs_max'] for e in els.values()])))
json.dump(clean_json(res), open(os.path.join(ROOT, 'results', f'02_turnover_{_name}.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ('elements', 'kappa_grid')}))
