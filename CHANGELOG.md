# Changelog

## 0.2.0

Fixed
- `symplectic_euler` and `stormer_verlet` were not symplectic when H couples q and p.
- `symplectic_error` returned the change in Σq·p, not a symplectic error.
- `liouville_volume` returned a ratio of distances, not a volume.
- A matrix of NaN passed `is_symplectic`.
- Bad sizes or numbers could panic or give quiet nonsense.
- `energy_drain` panicked on an empty trajectory.

Changed
- `symplectic_error` and `liouville_volume` take a matrix; `step_matrix` gives the matrix of a step.
- Integrators, `SymplecticForm::new`, `from_hamiltonian` and `inverse` return `Result`.
- Sizes are limited (`MAX_DIM`, `MAX_VALUES`).
