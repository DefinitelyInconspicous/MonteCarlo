# Overview

A Monte Carlo Python simulation (not professional-standard or 100% accurate) for modeling neutron interactions across 1D slabs and 3D multi-region geometries.

## How it Works

1. Neutrons start with an initial (set) energy and either a directional beam (+x in 1D slab mode, +z in 3D mode) or an isotropic direction distribution.
2. Each neutron takes a path length from an exponential distribution affected by the total macroscopic cross section of the material(s) used
3. The sampled distance is compared against the distance to the next material/region boundary or outer escape surface. If a boundary is reached first, the neutron steps across it without a collision (hence escapes if it leaves the geometry).
4. At a collision site, a target nuclide is sampled proportionally to its contribution to the cross section.
5. A neutron is absorbed into the material or undergoes elastic scattering in the center-of-mass (CM) frame, converts to the laboratory frame, updates energy and direction, and checks for thermalization.
6. A neutron history ends when it escapes, is reflected (1D slab), absorbed, or hits the collision cap (1000).

## Physics and Geometry Details

Each material entry provides mass density, molar mass, and a list of constituent nuclides with their stoichiometry, mass (amu), and cross sections. Total molar concentration and each nuclide's atomic number density are calculated from those inputs.

- **Cross sections:** Neutron energy is clamped to a valid range. Absorption cross sections scale relative to a thermal reference energy using each nuclide's absorption exponent, while scattering cross sections use the configured thermal scattering values.
- **Scattering angles:** When `forwardBias` is 0, the CM scattering cosine is sampled uniformly from -1 to 1. When non-zero, it is sampled from a linearly tilted distribution on -1 to 1 via bisection on the cumulative distribution function. The azimuthal angle is sampled uniformly from 0 to 2 * pi.
- **Direction and thermalization:** After scattering, the direction unit vector is rotated about the scattering axis and renormalized. When post-scatter energy drops below Boltzmann constant * temperature, a new energy is drawn. If that increases energy over the pre-scatter energy, the event is tagged as `upscat`; otherwise `scatter`.

### 1D Slab Mode

- Layers are stacked along the x-axis.
- At each step, the neutron checks the distance to the layer boundary and checks whether the step exits past the boundary of the material.

### 3D Geometry Mode

Supported shapes:

- **Sphere:** radius r
- **Cuboid:** half-extents (hx, hy, hz)
- **Ellipsoid:** radii (rx, ry, rz)
- **Cylinder:** radius r and half-height hz
- **Cone:** half-height hz, base radius r, tapering linearly to radius 0

`ExitDist` solves quadratic/linear ray-surface intersections to find boundary crossing distances, and `BuildRegions` constructs nested inner and outer regions for multi-region 3D runs.

## Materials and Sources

- **Materials:** Light Water (H2O), Heavy Water (D2O), Graphite (C), Beryllium (Be), Iron / Steel, Lead, Ordinary Concrete, and Boron Carbide (with support for custom materials and properties).
- **Sources:** Fission Fast (2 MeV), Fusion D-T (14.1 MeV), Epithermal (100 keV), Thermal (0.0253 eV), or Custom.

## Simulation Outputs

Both `SimulateSlab` and `SimulateGeometry` return a dictionary containing:

- **Tallies:** `transmitted`, `reflected`, `absorbed`, `thermalized_neutrons`
- **Energy metrics:** `final_energies_ev`, `sigma_t_init`, `mfp_init_cm`
- **Track histories:** `neutron_histories` (full per-neutron coordinates, energies, outcomes, collision counts, and event tuples) and `sample_tracks`

# Graphs and Analysis

The dashboard displays 4 graphs once the simulation runs:

- **1D slab:** Reactions/Depth, Neutrons/Terminal energy, Energy (mean and 10-90%)/Depth, and Energy/collision number

<img width="1953" height="878" alt="Screenshot 2026-12-08 at 13 06 09" src="https://github.com/user-attachments/assets/1c5f6216-41bc-4741-8fff-b559a4b5cb84" />

- **3D geometries:** Reactions/radius, Neutrons/Terminal energy, Energy (mean and 10-90%)/radius, and Energy/Collision number

<img width="1955" height="875" alt="Screenshot 2026-12-08 at 13 07 34" src="https://github.com/user-attachments/assets/f4285b6c-9cee-4d46-9c13-6a7085a16b48" />

The **Interaction tracks** tab shows the material geometry along with a set number of neutron pathways:

- **1D slab:**

<img width="1950" height="851" alt="Screenshot 2026-12-08 at 13 13 36" src="https://github.com/user-attachments/assets/2459c295-3859-4676-adc2-3e499a3fc500" />

- **3D geometries:**

Sphere:

<img width="917" height="831" alt="Screenshot 2026-12-08 at 13 11 10" src="https://github.com/user-attachments/assets/40766e98-4b24-4544-bde0-9f8a30d819c6" />

Cuboid:

<img width="980" height="820" alt="Screenshot 2026-12-08 at 13 11 29" src="https://github.com/user-attachments/assets/e3b9683d-afbf-4333-8c94-ecf13a87eb8e" />

Ellipsoid:

<img width="808" height="832" alt="Screenshot 2026-12-08 at 13 12 04" src="https://github.com/user-attachments/assets/b1cdd306-1c59-4b2a-b4e7-b08a8a2df94f" />

Cone:

<img width="872" height="835" alt="Screenshot 2026-12-08 at 13 12 24" src="https://github.com/user-attachments/assets/5c0da7bc-a843-44b2-b086-2a2c2d3ed02c" />

Both modes also include a neutron inspector menu for viewing individual collision histories and exporting data to CSV.

<img width="1989" height="1002" alt="Screenshot 2026-12-08 at 13 15 18" src="https://github.com/user-attachments/assets/b8340f47-b9d9-4e6d-afcd-97be9923a4a8" />

# Dependencies

- Python 3 standard library (`csv`, `math`, `random`, `tkinter`)
- `numpy`
- `matplotlib` (`TkAgg` backend, `FigureCanvasTkAgg`, `NavigationToolbar2Tk`, `Poly3DCollection`)
