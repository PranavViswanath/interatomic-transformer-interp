# Interatomic Transformer Interp

Opening up transformers that predict the energy of atoms, to see what they learned and to edit it.

| | Finding | Explainer |
|---|---|---|
| [cutting-u-out](cutting-u-out) | PET-XS picked up a +U rule from its training labels. Setting 6 of its neurons to zero switches that off, and oxygen settles where DFT puts it. | [page](https://claude.ai/artifact/1eUN8y2sZbFiYL3xWYHAZ3) |
| [attention-counts-bonds](attention-counts-bonds) | PET counts each atom's bonds with attention and uses the count to decide when an atom is full. Turn the count down by one and ammonia holds a fourth hydrogen. | [page](https://claude.ai/artifact/USKGqxDyVNKcG3qYxYd2xP) |

Each folder stands on its own, with its code, its results and a script that reproduces them. Both study [PET](https://github.com/lab-cosmo/upet), from the COSMO lab.
