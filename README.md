# Magnetic ordering in praseodymium compounds: programs

- `oneatom.py`: 2 singlets, susceptibility of one atom, solutions of J0*chi1(T)=lambda, tables
- `clusters.py`: 2 singlets, exact diagonalization on small tori (about 90 seconds)
- `doublet.py`: singlet and doublet with quantum nuclei, signs of traces, tables, small rings (about 7 minutes)
- `signs.py`: formulas for doubled spins, constants, bounds for the exchange, picture of the lower bound
- `both.py`: exchange on both components, check of the inequalities on small rings (about 1 minute)
- `electrons.py`: bounds for the susceptibility of the electrons, and order in praseodymium with exchange on both components, with rational numbers
- `metal.py`: praseodymium metal, mean field theory, magnetic moments, squeezed metal
- `threshold.py`: lower and upper bounds for the threshold of the electrons
- `spherical.py`: spherical version of the model, threshold and ordering temperature
- `small.py`: both components coupled at small exchange, rotation of the atoms and test operator, on small rings
- `signed.py`: exchange of arbitrary signs, check of the inequalities on random cases, example with triangles
- `meanfield.py`: many atoms per site with weak exchange of arbitrary signs, convergence to mean field theory, on a triangle
- `replicas.py`: singlet and doublet, formula for the susceptibility of one atom, estimates for n atoms and for many weak bonds
- `nuclei.py`: the nuclei are ordered when the electrons are, on small rings
- `compounds.py`: PrNi5, bounds from the measured constants, and the true exchange of the metal
- `picture.py`, `curves.py`: coordinates for the pictures

All programs need numpy and scipy, except for `electrons.py`, which needs only Python.
