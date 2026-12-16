"""03. Steering the attention count by one bond moves the octet limit by one bond.

Frames: X H_k, k = 1..6 (the k-th H scanned on r = 0.8..2.0 A by 0.1 plus 4.5 A, the others at the row's fixed
distance); B(k) = E(4.5) - min_r E, the binding of the k-th H. Steering (acb.steer.steer_sf): the count is read live from
the atom's block-0 shares and every block's centre-row and bond-row shares are set to the element's own hydride count
curve at count + dk. Nothing else is touched.
  f_up   = [B_-1(cap+1) - B_0(cap+1)] / [B_0(cap) - B_0(cap+1)]   the first forbidden bond binds when the atom counts one fewer
  f_down = [B_0(cap) - B_+1(cap)]     / [B_0(cap) - B_0(cap+1)]   the last allowed bond lets go when it counts one more
  B_0 is the dk = 0 run (the count read and written back at its own value), so f_up and f_down measure the effect of
  the one-bond shift alone. Both are reported for the 10 elements with capacity 2-4 and for all 14.
Control: the same-length push orthogonal to the curve's mean tangent (5 random directions, per block and row family).
One curve: dk = 0, the count read on the element's own curve and the shares written from the mean of the 14 elements'
curves; the fraction of each element's boundary B(cap) - B(cap+1) kept.

usage: PET_CKPT=checkpoints/<name>.ckpt python experiments/03_steering.py"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from acb.core import clean_json, CAP, ROW2, ROW3, _name
from acb.steer import sf_curves, steer_sf, ortho_dirs_sf, staircase, H_tokens
torch.set_grad_enabled(False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ELS = ROW2 + ROW3


def stair(Cc, Ce, X, dk=None, ortho=None, write=None):
    if dk is None: return staircase(X)
    return staircase(X, lambda g, k: steer_sf(Cc, Ce, H_tokens(g, k), dk, ortho=ortho, write=write))


CUR = {X: sf_curves(X) for X in ELS}
SHc = np.mean([CUR[X][0] for X in ELS], 0); SHe = np.mean([CUR[X][1] for X in ELS], 0)
res = dict(checkpoint=_name, elements={})
for X in ELS:
    cap = CAP[X]; Cc, Ce = CUR[X]
    R = dict(clean=stair(Cc, Ce, X), own0=stair(Cc, Ce, X, 0), own_m1=stair(Cc, Ce, X, -1), own_p1=stair(Cc, Ce, X, +1),
             shared0=stair(Cc, Ce, X, 0, write=(SHc, SHe)))
    om, op = [], []
    for sd in range(5):
        od = ortho_dirs_sf(Cc, Ce, sd); om.append(stair(Cc, Ce, X, -1, od)); op.append(stair(Cc, Ce, X, +1, od))
    R['ortho_m1'] = np.mean(om, 0); R['ortho_p1'] = np.mean(op, 0)
    B0 = R['own0']; D = B0[cap - 1] - B0[cap]
    f_up = (R['own_m1'][cap] - B0[cap]) / D; f_down = (B0[cap - 1] - R['own_p1'][cap - 1]) / D
    o_up = (R['ortho_m1'][cap] - B0[cap]) / D; o_down = (B0[cap - 1] - R['ortho_p1'][cap - 1]) / D
    keep = (R['shared0'][cap - 1] - R['shared0'][cap]) / (R['clean'][cap - 1] - R['clean'][cap])
    res['elements'][X] = dict(capacity=cap, f_up=f_up, f_down=f_down, ortho_f_up=o_up, ortho_f_down=o_down, shared_keep=keep,
                              staircases={k: v.tolist() for k, v in R.items()})
    print(f"{X} cap {cap}: clean {' '.join(f'{x:.2f}' for x in R['clean'])} | f_up {f_up:+.2f} f_down {f_down:+.2f} | off-curve {o_up:+.2f}/{o_down:+.2f} | shared keeps {keep:.2f}", flush=True)
e = res['elements']; E2 = [X for X in e if CAP[X] >= 2]
mean = lambda key, els: float(np.mean([e[X][key] for X in els]))
res['summary_capacity_ge_2'] = {k: mean(k, E2) for k in ('f_up', 'f_down', 'ortho_f_up', 'ortho_f_down', 'shared_keep')}
res['shared_keep_all14'] = mean('shared_keep', list(e))
res['summary_all14'] = {k: mean(k, list(e)) for k in ('f_up', 'f_down', 'ortho_f_up', 'ortho_f_down')}
s = res['summary_capacity_ge_2']
json.dump(clean_json(res), open(os.path.join(ROOT, 'results', f'03_steering_{_name}.json'), 'w'), indent=1)
print(json.dumps(dict(summary=s, shared_keep_all14=res['shared_keep_all14'])))
