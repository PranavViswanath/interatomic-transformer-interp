"""01. PET's attention draws the bond line.

Every structure of the MAD-test molecular subsets; centres are the atoms of the 14 elements Li..F and Na..Cl, with
every neighbour token PET keeps. b = attention the centre pays to a neighbour, averaged over blocks and heads. The
model's own line b* is the valley of the log10 b density between its two rightmost modes, found without labels.
Scored against the covalent label d < 1.2 (r_cov,i + r_cov,j): AUC of b and balanced accuracy of b > b*, over all pairs
and in the 1.6-2.6 A zone where distance alone is ambiguous.
usage: PET_CKPT=checkpoints/<name>.ckpt python experiments/01_bond_line.py"""
import os, sys, json
import numpy as np, torch
from ase.io import read
from ase.data import covalent_radii as RCOV
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from acb.core import clean_json, m, fwd3, ROW2, ROW3, _name
torch.set_grad_enabled(False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
ELS = set(ROW2 + ROW3)
MOL = {'SPICE', 'molecules', 'molcrystals', 'AT-AT', 'AT-AT-CG-CG', 'stachyose', 'DHA', 'Ac-Ala3-NHMe', 'buckyball-catcher'}


def valley(x):
    lb = np.log10(x[x >= 1e-6]); xs = np.linspace(lb.min(), lb.max(), 2000); kd = gaussian_kde(lb)(xs)
    mx = [k for k in range(1, len(xs) - 1) if kd[k] > kd[k - 1] and kd[k] >= kd[k + 1] and kd[k] >= 0.05 * kd.max()]; top = mx[-2:]
    return float(10 ** xs[top[0] + int(np.argmin(kd[top[0]:top[1] + 1]))]) if len(top) == 2 else float('nan')


def balanced_acc(pred, y): return 0.5 * (pred[y].mean() + (~pred[~y]).mean())


STR = [a for a in read(os.path.join(ROOT, 'data', 'mad-test-mad-settings.xyz'), ':') if a.info.get('subset', a.info.get('dataset')) in MOL]
bs, ds, cs = [], [], []
for a in STR:
    g = m.graph(a); rec = {}; fwd3(g, rec=rec); mt = m.meta
    ki, kj, sl = mt['ki'], mt['kj'], mt['slot']; Z = a.numbers; sym = a.get_chemical_symbols()
    keep = np.array([sym[i] in ELS for i in ki.tolist()])
    NLb = len([k for k in rec if isinstance(k, tuple) and k[0] == 'Afull'])
    b = torch.stack([rec[('Afull', l)][ki, :, 0, sl + 1].mean(1) for l in range(NLb)], 1).mean(1).cpu().numpy()
    d = mt['d'].cpu().numpy(); kin, kjn = ki.cpu().numpy(), kj.cpu().numpy()
    bs.append(b[keep]); ds.append(d[keep]); cs.append((d < 1.2 * (RCOV[Z[kin]] + RCOV[Z[kjn]]))[keep])
b, d, cov = np.concatenate(bs), np.concatenate(ds), np.concatenate(cs); zone = (d >= 1.6) & (d <= 2.6)
bstar = valley(b)
res = dict(checkpoint=_name, structures=len(STR), pairs=int(len(b)), covalent_share=float(cov.mean()), zone_pairs=int(zone.sum()),
           bstar=bstar, auc_b=float(roc_auc_score(cov, b)), auc_b_zone=float(roc_auc_score(cov[zone], b[zone])),
           auc_dist_zone=float(roc_auc_score(cov[zone], -d[zone])))
if np.isfinite(bstar):
    pred = b > bstar; res.update(balanced_accuracy=float(balanced_acc(pred, cov)), balanced_accuracy_zone=float(balanced_acc(pred[zone], cov[zone])))
json.dump(clean_json(res), open(os.path.join(ROOT, 'results', f'01_bond_line_{_name}.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
