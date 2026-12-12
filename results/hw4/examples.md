# Examples and failure analysis: same method, other disciplines

Seed 0; 2778 test queries with at least one relevant candidate. Mean nDCG@10: L1 0.153, L2 0.177. L2 better on 1061 queries, L1 better on 727. Queries with no relevant paper in the top 10: L1 1221, L2 1111.

## What the top-10 neighbours share with the query

Share of retrieved papers that have at least one concept of each aspect in common with the query.

| System | method | object | problem |
|---|---|---|---|
| L1 shared vector | 0.115 | 0.099 | 0.111 |
| L2 method sub-vector | 0.138 | 0.069 | 0.089 |

## nDCG@10 by the query's primary discipline (>= 30 queries)

| Discipline | n | L1 | L2 |
|---|---|---|---|
| Condensed Matter, Materials & Applied Physics | 2160 | 0.156 | 0.183 |
| Atomic, Molecular & Optical | 235 | 0.107 | 0.115 |
| Statistical Physics | 122 | 0.157 | 0.199 |
| Quantum Information | 79 | 0.149 | 0.156 |
| General Physics | 39 | 0.149 | 0.166 |
| Nonlinear Dynamics | 35 | 0.116 | 0.092 |

## nDCG@10 by how common the query's most common method label is (training papers)

| Training papers with that label | n | L1 | L2 |
|---|---|---|---|
| 0-100 | 323 | 0.099 | 0.100 |
| 100-300 | 853 | 0.103 | 0.122 |
| 300-1000 | 1175 | 0.194 | 0.217 |
| 1000-max | 427 | 0.178 | 0.232 |

## Successes (L2 good and better than L1)

**Thermal fluctuations in nuclear pasta** (Nuclear Physics; doi 10.1103/physrevc.103.055810). Method: Molecular dynamics. Object: Neutron stars & pulsars. Relevant candidates: 646. nDCG@10 L1 0.23, L2 0.84. Top L2 neighbours:

- Equation of state of polydisperse hard-disk mixtures in the high-density regime (Polymers & Soft Matter) – method: Molecular dynamics; object: Classical fluids [shares method]
- Molecular dynamics modeling of mechanical loss in amorphous tantala and titania-doped tantala (Condensed Matter, Materials & Applied Physics) – method: Molecular dynamics, Two-level models; object: Oxides, Amorphous materials, Transition metals [shares method]
- Orientation of plastic rearrangements in two-dimensional model glasses under shear (Polymers & Soft Matter) – method: Molecular dynamics; object: Amorphous materials, Glasses [shares method]

**“Parking-garage” structures in nuclear astrophysics and cellular biophysics** (Nuclear Physics; doi 10.1103/physrevc.94.055801). Method: Molecular dynamics. Object: Neutron stars & pulsars. Relevant candidates: 680. nDCG@10 L1 0.48, L2 1.00. Top L2 neighbours:

- Entropy-driven docosahedral short-range order in simple liquids and glasses (Condensed Matter, Materials & Applied Physics) – method: Molecular dynamics; object: Liquids [shares method]
- Nonaffine rearrangements of atoms in deformed and quiescent binary glasses (Polymers & Soft Matter) – method: Molecular dynamics; object: Glasses [shares method]
- Searching for crystal-ice domains in amorphous ices (Condensed Matter, Materials & Applied Physics) – method: Molecular dynamics; object: Amorphous materials [shares method]

**Pattern formation in skyrmionic materials with anisotropic environments** (Condensed Matter, Materials & Applied Physics; doi 10.1103/physrevb.94.104434). Method: Monte Carlo methods. Object: Magnetic systems, Ultrathin films. Relevant candidates: 171. nDCG@10 L1 0.33, L2 0.82. Top L2 neighbours:

- Solid-liquid transition of skyrmions in a two-dimensional chiral magnet (Statistical Physics) – method: Monte Carlo methods, Heisenberg model; object: Equilibrium lattice models [shares method]
- Anisotropy in electrical conductivity of two-dimensional films containing aligned nonintersecting rodlike particles: Continuous and lattice models (Statistical Physics) – method: Monte Carlo methods; object: Disordered systems [shares method]
- Voltage-Driven High-Speed Skyrmion Motion in a Skyrmion-Shift Device (General Physics) – method: Landau-Lifschitz-Gilbert equation, Micromagnetic modeling; object: Nanowires, Devices [no shared method]


## Failures (L2 finds no relevant paper)

**Dynamics of liquids in the large-dimensional limit** (Statistical Physics; doi 10.1103/physreve.104.054606). Method: First-principles calculations, Mean field theory, Dynamical mean field theory, Linear response theory. Object: Glasses, Liquids, Glassy systems. Relevant candidates: 1776. nDCG@10 L1 0.00, L2 0.00. Top L2 neighbours:

- Phase-space stochastic quantum hydrodynamics for interacting Bose gases (Atomic, Molecular & Optical) – method: Stochastic differential equations, Hydrodynamics, Phase space methods; object: Ultracold gases, Quantum fluids & solids, Collective dynamics [no shared method]
- Path integral approach unveils role of complex energy landscape for activated dynamics of glassy systems (Condensed Matter, Materials & Applied Physics) – method: Path-integral methods, Numerical approximation & analysis; object: Spin glasses, Glasses, Glassy systems [no shared method; shares object]
- Derivation of a hydrodynamic theory for mesoscale dynamics in microswimmer suspensions (Condensed Matter, Materials & Applied Physics) – method: Fokker–Planck equation, Theories of collective dynamics & active matter; object: Active matter, Self-propelled particles [no shared method]

**Structure and electron dynamics of planetary states of Sr below the Sr+ 7d and 8p thresholds** (Atomic, Molecular & Optical; doi 10.1103/physreva.104.012812). Method: First-principles calculations, Schroedinger equation, Photoexcitation, Spectroscopy, Configuration interaction, Photoionization. Object: Rydberg atoms & molecules. Relevant candidates: 1226. nDCG@10 L1 0.00, L2 0.00. Top L2 neighbours:

- First Results on the Scalar WIMP-Pion Coupling, Using the XENON1T Experiment (Gravitation, Cosmology & Astrophysics) – method: Dark matter detectors; object: Weakly interacting massive particles [no shared method]
- First Results from the Taiwan Axion Search Experiment with a Haloscope at 19.6 μeV (Particles & Fields) – method: Cavity resonators; object: Axions [no shared method]
- Limits on the abundance of millicharged particles bound to matter (Nuclear Physics) – method: Dark matter detectors, Optical tweezers; object: Micromechanical & nanomechanical oscillators [no shared method]

**Bound states in the continuum for an array of quantum emitters** (Atomic, Molecular & Optical; doi 10.1103/physreva.100.023834). Method: First-principles calculations, Nonperturbative methods, Dipole approximation, Rotating wave approximation. Object: Quantum dots, Waveguides. Relevant candidates: 1057. nDCG@10 L1 0.00, L2 0.00. Top L2 neighbours:

- Localization on Certain Graphs with Strongly Correlated Disorder (Condensed Matter, Materials & Applied Physics) – method: Green's function methods, Exact diagonalization; object: Disordered systems [no shared method]
- Disorder-enhanced transport in a chain of lossy dipoles strongly coupled to cavity photons (Condensed Matter, Materials & Applied Physics) – method: Exact diagonalization; object: Disordered systems [no shared method]
- Spectral properties of a three-body atom-ion hybrid system (Condensed Matter, Materials & Applied Physics) – method: Quantum chemistry methods; object: Ultracold gases [no shared method]

