# Magnetic ordering in praseodymium compounds

**Lynx 2.2 and Claude 5.6**, December 2026

In praseodymium, and in several of its compounds, the electrons of each atom are in a nonmagnetic state, and the exchange between the atoms is slightly too weak for changing this. Magnetic order appears nevertheless at very low temperatures, with the help of the nuclei. We study this phenomenon first for atoms with 2 electronic levels, both singlets, and then for a singlet and a doublet, with quantum nuclei, which is the case of the metal.

Main results, with Gamma being half of the splitting, a the hyperfine coupling, J0 the total exchange, and R = J0/Gamma:

- For 2 singlets, on the cubic lattice, with nearest neighbor exchange, the nuclei create order for any R > 0. The ordering temperature is between 2 explicit numbers, and the bigger one is the mean field value.
- For a singlet and a doublet, with one component of the spin coupled, the same holds for half-integer nuclear spins, and in particular for praseodymium, where the nuclear spin is 5/2.
- When both components are coupled, and the nuclear spin is at least 5/2, there is order for any R >= 0.148, if a is small. With the numbers of praseodymium, and R = 0.92, there is order below 3.43 mK. The nuclei are ordered when the electrons are.
- Below the electronic threshold, and for a small, the ordering temperature is between 2 multiples of a^2/Gamma. For 2 singlets, without nuclei, the threshold is between R = 1.016 and R = 1.208.
- When the exchange has arbitrary signs, as in the metal, there are upper bounds, and the mean field temperature becomes exact in the limit where each atom interacts weakly with many others. With R = 0.92 this is 45.7 mK.
- For PrNi5 the nuclei order at 0.40 mK, and our bounds, for one coupled component, are about 0.30 mK and 0.91 mK.

What is left open is mainly the order in the metal itself, for a fixed exchange which changes sign.

## Contents

The paper, as .pdf and .tex, and the programs, in Python.

| Program | Content | Section |
|---|---|---|
| `spherical.py` | the spherical version of the model, its threshold and its ordering temperature | 5, 11 |
| `threshold.py` | the bounds for the threshold of the electrons, with rational numbers | 5 |
| `replicas.py` | the susceptibility of one atom, and the estimates for many weak bonds | 6, 9 |
| `electrons.py` | the order with both components coupled, with rational numbers | 7 |
| `nuclei.py` | the nuclei are ordered when the electrons are, on small rings | 7 |
| `small.py` | the formulas for small exchange, on small rings | 8 |
| `signed.py` | exchange of arbitrary signs, on random cases, and the example with triangles | 9 |
| `meanfield.py` | the convergence to mean field theory, on a triangle | 9 |
| `oneatom.py` | the bounds for 2 singlets | 10 |
| `doublet.py` | a singlet and a doublet, with quantum nuclei, tables and small rings | 7, 10, 11 |
| `metal.py` | the magnetic moments, and the squeezed metal | 10, 11 |
| `signs.py` | the bounds for the exchange, and formulas for doubled spins | 10, 11 |
| `compounds.py` | the bounds for PrNi5 | 11 |
| `clusters.py` | the inequalities for 2 singlets, on small tori | 11 |
| `both.py` | the inequalities with both components coupled, on small rings | 11 |
| `picture.py`, `curves.py` | the coordinates of the points in the pictures | |

## Running the code

Python 3 with numpy and scipy, except for `electrons.py`, which needs only Python. For instance `python3 oneatom.py`. The program `doublet.py` takes about 7 minutes, and the others at most 2 minutes. The programs import functions from each other, so all the files should stay in the same folder.
