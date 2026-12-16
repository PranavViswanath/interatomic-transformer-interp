# Attention Counts Bonds

**[PET](https://huggingface.co/lab-cosmo/upet), an interatomic transformer, counts bonds the way language models count characters, and rediscovered the octet rule to decide when an atom is full.**

Explainer: https://claude.ai/artifact/USKGqxDyVNKcG3qYxYd2xP

PET-MAD learns energies, forces and stresses from atom positions and species. It is never given bonds. This
repository traces how it decides whether an atom can take another bond.

Each atom keeps part of its attention on its own token and gives the rest to its neighbours. In hydride frames the
share it gives away rises with every added hydrogen, so it counts bonds. An untrained PET has this counter too.
Training adds a bond line, so attention goes to bonded neighbours and not to the others, and a point where counting
more stops lowering the energy. That point sits at the octet valence min(n, 8 − n) on all 14 elements from Li to F
and Na to Cl.

Setting the count by hand moves the limit. In the NH₃ frame with nitrogen's count turned down by one, a fourth
hydrogen binds at 6.45 eV, in the range of the first three (6.4–6.8 eV). Claude 3.5 Haiku tracks line length with a
similar mechanism, using the newline as an attention sink ([Gurnee et al. 2026](https://arxiv.org/abs/2601.04480)).

## Results

PET-MAD-S v1.6.0 unless noted. Every number is in `results/`.

| | Result | Control |
|---|---|---|
| Attention draws the bond line | at its own label-free threshold b* = 0.085, the attention an atom pays a neighbour separates bonded from non-bonded neighbours at balanced accuracy 0.999 (AUC 1.000; 303,658 directed atom–neighbour pairs in 353 structures from the MAD-test molecular subsets; bonds by covalent radii) | untrained PET, AUC 0.73–0.75 |
| The counter comes free | in hydride frames the share leaving each atom rises with every added hydrogen on 14/14 elements | the same in all three untrained seeds |
| Reading it is learned | the energy gained per counted bond turns negative within half a bond of the octet valence on 14/14 elements (correlation 0.99); PET-MAD-XS 12/14 | untrained 0–4/14, at a signal 34–45× weaker |
| The count is causal | count one fewer and the first bond past the octet binds (f_up 0.91, range 0.66–1.19); count one more and the last allowed bond lets go (f_down 0.66, range 0.51–0.80); PET-MAD-XS 0.95 and 0.75 | the same push off the count curve, 0.21 and 0.11 |
| One curve for all elements | writing a single count curve shared by all 14 elements keeps 0.92 of the octet boundary on average (0.73–1.14) | |
| The route | 16 pieces chosen on the other elements, led by block 1's attention head 4, bond MLP and merges on the existing bonds, undo 0.81 of the edit on the held-out element and reproduce 0.77 of it on their own; for the opposite edit 0.88 and 0.94 | |
| The staircase matches DFT | r2SCAN DFT on the same frames shows the step at the octet valence on 14/14 elements; PET differs from it by 0.16 eV on average up to the valence and 0.42 eV past it | |

f_up and f_down are the fraction of the octet step, B(valence) − B(valence + 1), gained or lost, against the run with
the count read and written back unchanged. They and the route numbers are means and medians over the 10 elements with
valence 2–4. Over all 14 elements f_up is 0.86 and f_down 0.53.

Nitrogen in its hydride frames, binding of each added hydrogen (eV):

| H | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| PET | 6.44 | 6.75 | 6.81 | 1.26 | 0.62 |
| count read and written back unchanged | 6.54 | 6.76 | 6.67 | 1.64 | 1.02 |
| count turned down by one | 3.62 | 6.55 | 6.96 | **6.45** | 0.47 |

## Reproduce

```bash
pip install torch ase scipy scikit-learn metatrain metatomic-torch upet    # ENVIRONMENT.md has the exact versions
# checkpoints/pet-mad-s-v1.6.0.ckpt, checkpoints/pet-mad-xs-v1.6.0.ckpt  (Hugging Face lab-cosmo/upet)
# data/mad-test-mad-settings.xyz                                          (Hugging Face lab-cosmo/pet-mad, benchmarks/)
bash run_all.sh
```

A few hours on one GPU. Experiment 00 runs first, since it measures the energy scale the others use. The DFT staircase
is committed in `dft/`; regenerating it needs pyscf and the three scripts there, run from `dft/`.

## Files

```
acb/            PET-MAD rewritten with hooks on every attention map and MLP
  pet.py          the forward pass, within 1.4e-6 raw units (4e-6 eV) per atom of official metatrain, 17 structures per checkpoint
  core.py         hydride frames, element constants, the forward with hooks
  steer.py        reading the count off attention and setting it
  route.py        restoring and injecting single pieces of the network
experiments/
  00_verify_replica.py   the rewrite against official metatrain (trained and untrained checkpoints)
  01_bond_line.py        the bond line attention draws on natural molecules
  02_turnover.py         the free counter, and where counting more stops lowering the energy
  03_steering.py         moving the count by one bond
  04_route.py            the pieces that carry the count to the decision
  05_dft.py              PET's staircase against DFT
  make_untrained.py      PET-MAD-S's architecture with default initialisation
dft/            the DFT staircase (r2SCAN, def2-TZVP, spin-restricted, Fermi smearing) and the scripts that made it
results/        every number above
```

## Credits

PET-MAD v1.6.0 is from the COSMO lab's UPET release ([lab-cosmo/upet](https://github.com/lab-cosmo/upet); PET-MAD,
[Mazitov et al. 2025](https://arxiv.org/abs/2503.14118)). The octet rule is from G. N. Lewis,
[The Atom and the Molecule](https://doi.org/10.1021/ja02261a002) (1916).
