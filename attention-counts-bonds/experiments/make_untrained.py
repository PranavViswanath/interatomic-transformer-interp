"""Untrained control: PET-MAD-S's architecture with every submodule's reset_parameters() called (PyTorch default
initialisation of every layer with weights: embeddings, attention, MLPs, heads). Buffers without parameters (the
energy scaler and composition baseline) keep their values. Saved in the layout acb.pet reads. Seeds 1, 2, 3.
usage: python experiments/make_untrained.py <seed>"""
import sys, os, torch, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from metatrain.utils.io import load_model
from acb.checkpoint import load
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
seed = int(sys.argv[1]); torch.manual_seed(seed)
src = os.path.join(ROOT, 'checkpoints', 'pet-mad-s-v1.6.0.ckpt')
mo = load_model(src); mo = mo.model if hasattr(mo, 'model') else mo
n = 0
for mod in mo.modules():
    if hasattr(mod, 'reset_parameters') and mod is not mo: mod.reset_parameters(); n += 1
ck = load(src); w = ck['wrapped_model_checkpoint'] if 'wrapped_model_checkpoint' in ck else ck
sd = {k: v.detach().clone() for k, v in mo.state_dict().items() if torch.is_tensor(v)}
torch.save(dict(model_data=dict(model_hypers=w['model_data']['model_hypers']), best_model_state_dict=sd, model_state_dict=None),
           os.path.join(ROOT, 'checkpoints', f'pet-untrained-s-seed{seed}.ckpt'))
print(f'seed {seed}: reset {n} modules, {len(sd)} tensors')
