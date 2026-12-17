"""The same edit in the official PET code. Writes the edited checkpoint with edit.py, loads both files with metatrain, and compares every energy with ours.

Needs metatrain, metatomic-torch and ase (see ENVIRONMENT.md). Runs on the CPU."""
import sys, warnings; sys.path.insert(0, '.'); warnings.filterwarnings('ignore')
from ase import Atoms
from metatomic.torch import ModelOutput, systems_to_torch
from metatrain.utils.io import load_model
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from edit import edit
from six.lab import *

FOLDER = os.environ.get('PET_CHECKPOINTS', os.path.join(ROOT, 'checkpoints')); before, after = (os.path.join(FOLDER, n + '.ckpt') for n in (MODEL, 'pet-omat-xs-six-off')); print('arrays changed, numbers zeroed:', edit(before, after))
names = [f'{m} slab with O' for m in WITH_U + ['Cu', 'Al', 'Pt']] + [f'{m}{x}' for m in ('V', 'Fe', 'W', 'Cu', 'Ti') for x in 'OFS']
S = [pbe_slab(m) for m in WITH_U + ['Cu', 'Al', 'Pt']] + [rocksalt(m, x) for m in ('V', 'Fe', 'W', 'Cu', 'Ti') for x in 'OFS']; G = PET(MODEL); ours = np.array([energies(G, S), energies(G, S, zero(G, SIX))]); size = np.array([len(s[0]) for s in S])


def official(path):
    m = load_model(path); m = (m.model if hasattr(m, 'model') else m).eval(); lists = m.requested_neighbor_lists(); E = []
    for sy, p, c in S:
        x = get_system_with_neighbor_lists(systems_to_torch(Atoms(sy, positions=p, cell=c, pbc=True), dtype=torch.float32), lists)
        with torch.no_grad(): E.append(m([x], {'energy': ModelOutput(per_atom=False)})['energy'].block().values.item())
    return np.array(E)


# the official energy also adds one constant per element, which an edit can't change, so the two codes are compared on what the edit does
theirs = np.array([official(before), official(after)]); change_ours, change_theirs = ours[1] - ours[0], theirs[1] - theirs[0]; miss = np.abs(change_ours - change_theirs) / size
for n, a, b in zip(names, change_ours, change_theirs): print(f'{n:15s} change in energy, eV: ours {a:9.4f} | official {b:9.4f}')
print(f'largest difference {miss.max():.1e} eV per atom'); save('05_official', dict(structures=names, change_ours_eV=change_ours, change_official_eV=change_theirs, largest_difference_eV_per_atom=miss.max()))
