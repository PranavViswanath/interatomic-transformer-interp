"""00. The replica is PET. For each checkpoint, compare acb.pet.PETGen's per-atom raw energies with official metatrain
(backend.predict) on one structure from each of the first 12 MAD-test subsets plus five molecules, and measure the
energy scale (official dE / raw dE on a rattled copy). Untrained seeds are rebuilt in metatrain exactly as
make_untrained.py builds them (same seed, reset_parameters on every submodule) and compared the same way.
Writes results/verify/<name>.json (differences in raw energy units; 1 raw unit = scale eV, about 2.72 eV).
usage: python experiments/00_verify_replica.py <checkpoint name> [--untrained-seed N]"""
import sys, os, json, collections, warnings, argparse
import numpy as np, torch, ase.io
from ase.build import molecule
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from metatrain.utils.io import load_model
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatomic.torch import systems_to_torch, ModelOutput
from acb.pet import PETGen

ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('--untrained-seed', type=int, default=None); a = ap.parse_args()
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
if a.untrained_seed is None:
    src = os.path.join(ROOT, 'checkpoints', f'{a.name}.ckpt'); mine_path = src
else:
    src = os.path.join(ROOT, 'checkpoints', 'pet-mad-s-v1.6.0.ckpt'); mine_path = os.path.join(ROOT, 'checkpoints', f'{a.name}.ckpt')
if a.untrained_seed is not None: torch.manual_seed(a.untrained_seed)          # before construction, as make_untrained.py does
llpr = load_model(src); mo = llpr.model.eval() if hasattr(llpr, 'model') else llpr.eval()
if a.untrained_seed is not None:
    for mod in mo.modules():
        if hasattr(mod, 'reset_parameters') and mod is not mo: mod.reset_parameters()
cap = {}; orig = mo.backend.predict
def wrapped(*x, **k):
    out = orig(*x, **k); cap['atomic'] = out[0]; return out
mo.backend.predict = wrapped
nls = mo.requested_neighbor_lists()
def official(atoms):
    s = get_system_with_neighbor_lists(systems_to_torch(atoms, dtype=torch.float32), nls)
    out = mo([s], {'energy': ModelOutput(per_atom=False)})
    return out['energy'].block().values.sum().item(), cap['atomic']['energy'][0].detach().flatten()
mine = PETGen(mine_path)
A = ase.io.read(os.path.join(ROOT, 'data', 'mad-test-mad-settings.xyz'), ':')
by = collections.defaultdict(list)
for k, at in enumerate(A): by[at.info.get('subset', at.info.get('dataset'))].append(k)
pick = [A[v[0]] for v in by.values()][:12] + [molecule(x) for x in ('CH4', 'NH3', 'H2O', 'C6H6', 'CH3CH2OH')]
worst = 0.0; scales = []
for at in pick:
    E, raw = official(at); g = mine.graph(at)
    with torch.no_grad(): mine.fwd(g); ea = mine.e_atom
    worst = max(worst, (raw.to(ea.device) - ea).abs().max().item())
    b = at.copy(); b.rattle(0.05, seed=1); E2, raw2 = official(b); scales.append((E2 - E) / (raw2.sum() - raw.sum()).item())
res = dict(name=a.name, structures=len(pick), worst_per_atom_raw=worst, scale=float(np.median(scales)), scale_spread=float(np.ptp(scales)),
           NL_ATT=mine.NL_ATT, untrained_seed=a.untrained_seed)
os.makedirs(os.path.join(ROOT, 'results', 'verify'), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, 'results', 'verify', f'{a.name}.json'), 'w'), indent=1)
print(json.dumps(res))
