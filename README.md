# symplectic-geometry

**Symplectic matrices, Hamiltonian systems, and symplectic integrators — pure Rust, zero dependencies.**

## The Big Idea: Symplectic = Rotation in Phase Space

Imagine you're tracking a pendulum. At every moment, you know two things: where it is (position *q*) and how fast it's moving (momentum *p*). These two numbers define a point in **phase space** — a 2D map of every possible state.

Now run time forward. The point traces out a path. Here's the key question: **does the path distort the map, or just rotate on it?**

```text
Standard Euler integration:          Symplectic integration:

    p                                   p
    |   ·  ·                            |    · · · ·
    |  ·    ·  ← spirals outward       |   ·       ·  ← stays on circle
    | ·      ·                          |  ·         ·
    |·        ·                         | ·           ·
    +----------→ q                      +-------------→ q
    Energy leaks → orbit grows          Energy conserved → orbit preserved
```

A linear map *M* is **symplectic** when *MᵀJM = J*, where *J* is the canonical symplectic form. Such a map preserves phase-space volume (Liouville's theorem), though not necessarily distances: it need not be a rotation. For a small enough step, a symplectic integrator's energy error stays bounded and oscillates instead of drifting.

## Why This Matters

If you simulate a Hamiltonian system (anything from orbital mechanics to molecular dynamics to quantum spin chains) with a standard integrator, energy drifts. Slowly at first, then catastrophically. The orbit spirals out. After 10,000 steps you're simulating a different system.

Symplectic integrators keep this structure, so for stable step sizes the energy error stays bounded over very long runs. A step that is too large still blows up.

## Quick Start

```rust
use symplectic_geometry::{HamiltonianSystem, energy_drain};

fn main() -> Result<(), String> {
    // Harmonic oscillator: H = (p² + q²) / 2
    // H-matrix is the 2×2 identity
    let h = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let q0 = vec![1.0];  // start at q=1
    let p0 = vec![0.0];  // zero momentum

    let sys = HamiltonianSystem::new(h, q0, p0);

    // Compare three integrators over 50 time units (5000 steps of dt=0.01)
    let euler_traj = sys.euler(0.01, 5000)?;
    let symp_traj  = sys.symplectic_euler(0.01, 5000)?;
    let verlet_traj = sys.stormer_verlet(0.01, 5000)?;

    let euler_drain = energy_drain(&sys, &euler_traj);
    let symp_drain  = energy_drain(&sys, &symp_traj);
    let verlet_drain = energy_drain(&sys, &verlet_traj);

    let euler_max = euler_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    let symp_max  = symp_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    let verlet_max = verlet_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

    println!("Standard Euler max drift:  {:.6}", euler_max);   // 0.324340 (grows)
    println!("Symplectic Euler max drift: {:.6}", symp_max);    // 0.002513 (bounded)
    println!("Störmer-Verlet max drift:   {:.6}", verlet_max);  // 0.000012
    Ok(())
}
```

## The Three Integrators

### Standard Euler — The Cautionary Tale

```text
x_{n+1} = x_n + dt · f(x_n)
```

First-order, cheap, and **dangerous** for Hamiltonian systems. Each step translates the state in phase space. The step map is not symplectic. On an oscillator the energy only goes up. After enough steps, your simulation is fiction.

Use it only as a baseline to see how badly things can go wrong.

### Symplectic Euler — The First Guardrail

```text
p_{n+1} = p_n - dt · ∂H/∂q(q_n, p_{n+1})   (momentum first)
q_{n+1} = q_n + dt · ∂H/∂p(q_n, p_{n+1})
```

Still first-order, but the asymmetric update creates a symplectic map. For a stable step size the energy oscillates around the true value with amplitude ~O(dt). The orbit stays on a slightly deformed energy surface.

When *H* mixes *q* and *p*, the momentum update is implicit and is solved exactly (the system is linear). The trick: by using the *updated* momentum to advance position, the combined map becomes a canonical transformation. Each step is area-preserving.

### Störmer-Verlet (Leapfrog) — The Gold Standard

```text
p_{n+1/2} = p_n       - (dt/2) · ∂H/∂q(q_n, p_{n+1/2})                             half-kick
q_{n+1}   = q_n       + (dt/2) · [∂H/∂p(q_n, p_{n+1/2}) + ∂H/∂p(q_{n+1}, p_{n+1/2})]  drift
p_{n+1}   = p_{n+1/2} - (dt/2) · ∂H/∂q(q_{n+1}, p_{n+1/2})                         half-kick
```

Second-order, symplectic, **time-reversible**. This is the workhorse of computational physics. The half-step-at-the-beginning-and-end structure means each full step is the composition of two symplectic maps, which is automatically symplectic.

Energy oscillation is O(dt²) — an order of magnitude better than symplectic Euler at the same step size. And it's time-reversible: run it backwards and you retrace your steps exactly. Standard Euler can't do this.

The Verlet integrator is *the* reason molecular dynamics simulations can run for billions of steps without blowing up.

## The Symplectic Form

The mathematical heart of the library:

```text
J = [[ 0,  I],
     [-I,  0]]
```

This 2n×2n matrix defines the symplectic structure on phase space. Key properties:

- **J² = -I**: applying the symplectic form twice gives a 90° rotation
- **ω(u, v) = uᵀJv**: the symplectic product of two phase-space vectors
- **A matrix M is symplectic iff MᵀJM = J**: it preserves the symplectic form

```rust
use symplectic_geometry::{SymplecticForm, SymplecticMatrix};

// The canonical symplectic form on R⁴ (2 position + 2 momentum)
let omega = SymplecticForm::new(2)?;  // 4-dimensional phase space

// Symplectic product of canonical basis vectors
let q1 = vec![1.0, 0.0, 0.0, 0.0];  // first position
let p1 = vec![0.0, 0.0, 1.0, 0.0];  // first momentum
let prod = omega.symplectic_product(&q1, &p1);  // = 1.0 (canonical pair)

// Generate a symplectic matrix from a Hamiltonian
let h = vec![
    vec![2.0, 0.0, 0.5, 0.0],
    vec![0.0, 1.0, 0.0, 0.3],
    vec![0.5, 0.0, 3.0, 0.0],
    vec![0.0, 0.3, 0.0, 1.5],
];
let s = SymplecticMatrix::from_hamiltonian(&h)?;
assert!(s.is_symplectic(1e-4));  // MᵀJM = J ✓

// Symplectic inverse: M⁻¹ = -JMᵀJ (no matrix inversion needed!)
let inv = s.inverse()?;
```

The `from_hamiltonian` constructor computes exp(JH) using a Padé [6/6] approximation with scaling-and-squaring — a standard method. The symplectic inverse formula `-JMᵀJ` means you never need to solve a linear system; it's an algebraic identity.

## Energy Tracking

```rust
use symplectic_geometry::{
    energy_drain, liouville_volume, symplectic_error, HamiltonianSystem, Integrator,
};

let h = vec![vec![1.0, 0.5], vec![0.5, 2.0]]; // couples q and p
let sys = HamiltonianSystem::new(h, vec![1.0], vec![0.0]);
let traj = sys.stormer_verlet(0.01, 10_000)?;

// H(t) - H(0) for every step
let drain = energy_drain(&sys, &traj);

// The matrix of one step, checked directly
let m = sys.step_matrix(Integrator::StormerVerlet, 0.01)?;
assert!(symplectic_error(&m)? < 1e-12); // max |MᵀJM − J|
assert!((liouville_volume(&m)? - 1.0).abs() < 1e-12); // |det M|
```

## Multi-Dimensional Systems

All integrators handle arbitrary dimensions. A 2-particle system in 3D has a 12-dimensional phase space (2 × 3 positions + 2 × 3 momenta):

```rust
use symplectic_geometry::HamiltonianSystem;

// Two coupled oscillators (a 4D phase space)
let h = vec![
    // q₁  q₂  p₁  p₂ (H must be symmetric)
    vec![2.0, 0.5, 0.0, 0.0],  // q₁ potential + coupling
    vec![0.5, 1.0, 0.0, 0.0],  // q₂ potential + coupling
    vec![0.0, 0.0, 3.0, 0.0],  // p₁ kinetic
    vec![0.0, 0.0, 0.0, 1.5],  // p₂ kinetic
];
let q0 = vec![1.0, 0.5];
let p0 = vec![0.0, 1.0];
let sys = HamiltonianSystem::new(h, q0, p0);

let traj = sys.stormer_verlet(0.001, 10000)?;
```

## API Summary

| Type | Description |
|------|-------------|
| `SymplecticForm` | Canonical symplectic structure ω on R^{2n} |
| `SymplecticMatrix` | A matrix M satisfying MᵀJM = J |
| `Integrator` | `Euler`, `SymplecticEuler`, `StormerVerlet` |
| `HamiltonianSystem` | System defined by quadratic H(q,p) with integrators |
| `PhasePoint` | A point (q, p) in phase space |
| `Trajectory` | Time series of phase-space points |

| Function | Description |
|----------|-------------|
| `energy_drain` | H(t) − H(0) over a trajectory |
| `symplectic_error` | max \|MᵀJM − J\| of a matrix |
| `liouville_volume` | \|det M\|, the volume ratio of a linear map |

| Method on `HamiltonianSystem` | Order | Symplectic? | Time-reversible? |
|-------------------------------|-------|-------------|------------------|
| `euler` | 1 | ✗ | ✗ |
| `symplectic_euler` | 1 | ✓ | ✗ |
| `stormer_verlet` / `leapfrog` | 2 | ✓ | ✓ |

## Limitations

- **Errors, not guesses.** H must be symmetric and finite; unusable input gives an error (or NaN, `false`). Phase space is at most 256-dimensional and a trajectory at most 4,000,000 numbers.

- **Quadratic Hamiltonians only.** The Hamiltonian is encoded as a matrix H with H(x) = ½xᵀHx. Non-quadratic potentials (Lennard-Jones, Kepler) require a different approach — typically symplectic splitting (separating kinetic and potential energy).
- **Dense matrices.** No sparse representations. Fine for small-to-medium systems (up to ~100 DOF). For N-body simulations with N > 100, you'd want sparse linear algebra.
- **No adaptive step size.** The step size `dt` is fixed. Adaptive symplectic integrators exist but are significantly more complex.
- **No higher-order methods.** Fourth-order symplectic integrators (Yoshida, Forest-Ruth) can be built by composing Verlet steps. This library doesn't include them, but the infrastructure supports it.
- **f64 precision only.** No generic numerics.

## When to Use This

- **Physics simulations** where energy conservation matters (orbital mechanics, molecular dynamics, spin systems)
- **Teaching** — the code is readable, the tests demonstrate every property
- **Prototyping** — zero dependencies, works everywhere Rust does
- **Benchmarking** — compare your integrator against symplectic baselines

## When Not To

- Stiff systems (use implicit methods instead)
- Dissipative systems (symplecticity helps less when energy isn't conserved)
- Large-scale N-body (use a production MD library like GROMACS or HOOMD)

## Installation

```toml
[dependencies]
symplectic-geometry = "0.2"
```

## License

MIT

Part of the [SuperInstance OpenConstruct](https://github.com/SuperInstance/OpenConstruct) ecosystem.
