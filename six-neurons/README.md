# Weight space programming of MLIPs

**Editing 6 neurons inside [PET-XS](https://huggingface.co/lab-cosmo/upet) switches off its +U detector.**

Animated explainer: https://claude.ai/artifact/1eUN8y2sZbFiYL3xWYHAZ3

PET-OMat was trained on a database that follows the Materials Project's rule for the Hubbard U. Eight metals (V, Cr, Mn, Fe,
Co, Ni, Mo, W) get a +U correction, but only when oxygen or fluorine is present. The model learned to detect this on its own.
One attention head finds the oxygen, and six of the model's 3,072 hidden neurons fire if the atom is one of those metals.
Each molybdenum atom that fires them adds about 5 eV, so an oxygen dropped above one atom
gets stuck on top of it instead of bonding to several. With the output weights of those six neurons set to zero, and no retraining, it moves into the hollow between three atoms.
[DFT puts it there too](https://www.osti.gov/biblio/949902).

[Warford, Thiemann and Csányi](https://arxiv.org/abs/2601.21056) first showed that models trained on these labels push oxygen
away from +U metals.

## Use the edited model

```bash
pip install torch numpy pyarrow
python fetch.py
python edit.py checkpoints/pet-omat-xs-v1.0.0.ckpt checkpoints/pet-omat-xs-six-off.ckpt
```

The new file loads in metatrain and upet like the original. It is the same checkpoint with 3,072 numbers set to zero, out of 4.5 million.

## Results

| | As trained | Six off | Control |
|---|---|---|---|
| Oxygen let go above molybdenum from five places, where it ends | on one atom (3) or forced between three (2), +0.5 to +9.8 eV | **in the hollow between three atoms every time, −5.2 to −5.3 eV** | |
| Oxygen on seven +U metals, error against PBE | 23.3 eV | **2.7 eV** | 50 random sets of six leave 23.1 to 23.5 eV |
| The four of those never used to pick the neurons (Cr, Co, Ni, Mo) | 24.3 eV | **2.9 eV** | |
| Oxygen on 13 other metals | 0.61 eV | 0.61 eV | |
| Extra energy per +U metal atom, 2,076 real oxides and fluorides | 2.41 eV | **0.39 eV** | |
| Force error on those oxides (median) | 220 meV/Å | **177 meV/Å** | better on 75% of them |

Head 3 of the first block gives the oxygen all of the metal's attention, on all seven metals. The six neurons stay near zero for
molybdenum alone and for copper with oxygen.

## Does it break anything else?

I checked three ways.

| | As trained | Six off |
|---|---|---|
| 1,316 materials the rule doesn't apply to (crystals, surfaces, molecules, clusters), change in energy | | median 0.27 meV/atom, 98% under 5 |
| 1,700 more from MatPES, energy error against DFT (oxides without a +U metal) | 22.1 meV/atom | 21.9 meV/atom |
| The same 1,700, force error against DFT (oxides without a +U metal) | 100 meV/Å | 101 meV/Å |

The change is about a hundred times smaller than the error the model already has.

I also made the edit in the official PET code. Its energies change by the same amount as ours on 25 structures, to 0.000002 eV per atom.

## What's left

- **About 0.4 eV per metal atom is still there.** A wider set of 32 neurons brings it to 0.14 eV, but moves other materials by 2.7 meV per
  atom instead of 0.27. Next is a search that gets both.
- **Iron, cobalt and nickel still hold oxygen too loosely.** Molybdenum, vanadium and tungsten are the closest to PBE.
- **A few materials move more than the rest,** up to 23 meV per atom. Half of the top ten contain rhenium. Adding them to the materials a neuron has
  to stay quiet on should fix that.
- **This is the smallest PET-OMat.** The same approach works on S, M and L with more neurons. XL keeps the rule in its bond layers and needs its own search.

## Reproduce

```bash
bash run_all.sh      # a bit over an hour on an 8 GB laptop GPU, versions in ENVIRONMENT.md
```

```
six/            PET's forward pass from the raw weights, the structures, and the six neurons
edit.py         writes the edited checkpoint, without unpickling the original
experiments/    01 find the neurons, with controls      02 drop the oxygen      03 real oxides
                04 everything else                      05 the official code
results/        every number above, checked by check.py
docs/           the explainer page
```

The six were chosen on vanadium, iron and tungsten, by how strongly each neuron adds to oxygen on them. I settled on six after
seeing the ranking, where the fourth takes the error from 6.2 to 2.9 eV and later ones add little.

PET-OMat is from the COSMO lab's [UPET release](https://github.com/lab-cosmo/upet). The real oxides are from
[MatPES](https://arxiv.org/abs/2503.04070) and the other materials from [PET-MAD's](https://huggingface.co/lab-cosmo/pet-mad) test set. "Weight-space programming" is from
[Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/)
