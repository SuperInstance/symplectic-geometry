//! # symplectic-geometry
//!
//! Symplectic matrices, Hamiltonian systems, and symplectic integrators.
//! Pure Rust, zero external dependencies.

// Index loops read like the matrix formulas.
#![allow(clippy::needless_range_loop)]

// ── Type aliases & helpers ──────────────────────────────────────────

type Matrix = Vec<Vec<f64>>;
type Vector = Vec<f64>;

/// The largest phase-space dimension (2n) accepted.
pub const MAX_DIM: usize = 256;
/// The most numbers, `(steps + 1) * 2n`, that one trajectory may hold.
pub const MAX_VALUES: usize = 4_000_000;

/// The side of a square, finite matrix of even dimension up to [`MAX_DIM`].
fn phase_dim(m: &Matrix) -> Result<usize, String> {
    let dim = m.len();
    let square = m
        .iter()
        .all(|r| r.len() == dim && r.iter().all(|v| v.is_finite()));
    if dim == 0 || !dim.is_multiple_of(2) || dim > MAX_DIM || !square {
        return Err(format!(
            "need a finite square matrix of even size from 2 to {MAX_DIM}"
        ));
    }
    Ok(dim)
}

/// [`phase_dim`], and symmetric, as the matrix of a quadratic form here must be.
fn symmetric_dim(h: &Matrix) -> Result<usize, String> {
    let dim = phase_dim(h)?;
    for i in 0..dim {
        for j in 0..i {
            if (h[i][j] - h[j][i]).abs() > 1e-12 * (1.0 + h[i][j].abs()) {
                return Err(format!("H is not symmetric at ({i}, {j})"));
            }
        }
    }
    Ok(dim)
}

/// A point in phase space: (q, p).
#[derive(Debug, Clone)]
pub struct PhasePoint {
    pub q: Vector,
    pub p: Vector,
}

/// A trajectory through phase space.
#[derive(Debug, Clone)]
pub struct Trajectory {
    pub points: Vec<PhasePoint>,
    pub times: Vec<f64>,
}

// ── Matrix utilities ────────────────────────────────────────────────

fn mat_zeros(rows: usize, cols: usize) -> Matrix {
    vec![vec![0.0; cols]; rows]
}

fn mat_identity(n: usize) -> Matrix {
    let mut m = mat_zeros(n, n);
    for i in 0..n {
        m[i][i] = 1.0;
    }
    m
}

fn mat_transpose(a: &Matrix) -> Matrix {
    let rows = a.len();
    let cols = a[0].len();
    let mut t = mat_zeros(cols, rows);
    for i in 0..rows {
        for j in 0..cols {
            t[j][i] = a[i][j];
        }
    }
    t
}

fn mat_mul(a: &Matrix, b: &Matrix) -> Matrix {
    let r = a.len();
    let c = b[0].len();
    let k = b.len();
    let mut out = mat_zeros(r, c);
    for i in 0..r {
        for j in 0..c {
            let mut s = 0.0;
            for l in 0..k {
                s += a[i][l] * b[l][j];
            }
            out[i][j] = s;
        }
    }
    out
}

fn mat_scale(a: &Matrix, s: f64) -> Matrix {
    a.iter()
        .map(|row| row.iter().map(|v| v * s).collect())
        .collect()
}

fn mat_add(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    let mut out = mat_zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out[i][j] = a[i][j] + b[i][j];
        }
    }
    out
}

fn mat_add_rect(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter().zip(b).map(|(x, y)| vec_add(x, y)).collect()
}

/// Matrix exponential via scaling-and-squaring with Padé approximation (order 6).
fn mat_exp(a: &Matrix) -> Option<Matrix> {
    let n = a.len();
    // Compute Frobenius norm to choose scaling factor
    let mut norm = 0.0;
    for i in 0..n {
        for j in 0..n {
            norm += a[i][j] * a[i][j];
        }
    }
    norm = norm.sqrt();

    let mut s = 0usize;
    let mut scaled = a.clone();
    if norm > 1.0 {
        // The caller bounds the norm, so this stays small.
        s = norm.log2().ceil() as usize + 2;
        scaled = mat_scale(a, 0.5_f64.powi(s as i32));
    }

    // Padé [6/6] approximation: exp(A) ≈ D^{-1} N
    // where N = sum_{k=0}^{6} c_k A^k, D = sum_{k=0}^{6} (-1)^k c_k A^k
    // c_k = (2p - k)! p! / ((2p)! k! (p - k)!)
    // For p=6: c = [1, 1/2, 5/44, 1/66, 1/792, 1/15840, 1/665280]
    let c: [f64; 7] = [
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15840.0,
        1.0 / 665280.0,
    ];

    let mut powers = Vec::with_capacity(7);
    powers.push(mat_identity(n));
    for k in 1..=6 {
        powers.push(mat_mul(&powers[k - 1], &scaled));
    }

    let mut numer = mat_zeros(n, n);
    let mut denom = mat_zeros(n, n);
    for k in 0..=6 {
        let cn = mat_scale(&powers[k], c[k]);
        let cd = mat_scale(&powers[k], c[k] * if k % 2 == 0 { 1.0 } else { -1.0 });
        numer = mat_add(&numer, &cn);
        denom = mat_add(&denom, &cd);
    }

    // Solve denom * result = numer via Gauss-Jordan (small matrices)
    let result = solve_linear(&denom, &numer)?;

    // Repeated squaring
    let mut result = result;
    for _ in 0..s {
        result = mat_mul(&result, &result);
    }
    Some(result)
}

/// Solve AX = B via Gauss-Jordan elimination.
fn solve_linear(a: &Matrix, b: &Matrix) -> Option<Matrix> {
    let n = a.len();
    let m = b[0].len();
    // Augmented matrix
    let mut aug = mat_zeros(n, n + m);
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        for j in 0..m {
            aug[i][n + j] = b[i][j];
        }
    }

    for col in 0..n {
        // Partial pivoting
        let mut max_row = col;
        let mut max_val = aug[col][col].abs();
        for row in (col + 1)..n {
            if aug[row][col].abs() > max_val {
                max_val = aug[row][col].abs();
                max_row = row;
            }
        }
        aug.swap(col, max_row);

        let pivot = aug[col][col];
        if !(pivot.is_finite() && pivot != 0.0) {
            return None;
        }
        for j in 0..(n + m) {
            aug[col][j] /= pivot;
        }
        for row in 0..n {
            if row != col {
                let factor = aug[row][col];
                for j in 0..(n + m) {
                    aug[row][j] -= factor * aug[col][j];
                }
            }
        }
    }

    let mut result = mat_zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            result[i][j] = aug[i][n + j];
        }
    }
    Some(result)
}

// ── Symplectic Vector Space ─────────────────────────────────────────

/// The canonical symplectic form ω on a 2n-dimensional vector space.
///
/// Represented as the block matrix J = [[0, I_n], [-I_n, 0]].
#[derive(Debug, Clone)]
pub struct SymplecticForm {
    pub dim: usize, // 2n
    j_matrix: Matrix,
}

impl SymplecticForm {
    /// Create the canonical symplectic form on R^{2n}.
    /// `n` from 1 to `MAX_DIM / 2`.
    pub fn new(n: usize) -> Result<Self, String> {
        if n == 0 || n > MAX_DIM / 2 {
            return Err(format!("n must be from 1 to {}", MAX_DIM / 2));
        }
        let dim = 2 * n;
        let mut j = mat_zeros(dim, dim);
        // J = [[0, I], [-I, 0]]
        for i in 0..n {
            j[i][n + i] = 1.0;
            j[n + i][i] = -1.0;
        }
        Ok(Self { dim, j_matrix: j })
    }

    /// The canonical J matrix.
    pub fn j(&self) -> &Matrix {
        &self.j_matrix
    }

    /// Compute the symplectic product ω(u, v) = uᵀ J v.
    /// NaN (not known) if either vector does not have length `dim`.
    pub fn symplectic_product(&self, u: &Vector, v: &Vector) -> f64 {
        if u.len() != self.dim || v.len() != self.dim {
            return f64::NAN;
        }
        let jv = mat_vec(&self.j_matrix, v);
        dot(u, &jv)
    }
}

fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn mat_vec(m: &Matrix, v: &Vector) -> Vector {
    m.iter()
        .map(|row| row.iter().zip(v.iter()).map(|(a, b)| a * b).sum())
        .collect()
}

fn vec_add(a: &Vector, b: &Vector) -> Vector {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

// ── Symplectic Matrix ───────────────────────────────────────────────

/// A symplectic matrix M ∈ Sp(2n, R), satisfying Mᵀ J M = J.
#[derive(Debug, Clone)]
pub struct SymplecticMatrix {
    pub data: Matrix,
}

impl SymplecticMatrix {
    /// Wrap a raw matrix as a SymplecticMatrix (no validation).
    pub fn new(data: Matrix) -> Self {
        Self { data }
    }

    /// Whether Mᵀ J M = J within `tol`. False for a matrix that is not square
    /// of even size, or holds a number that is not finite.
    pub fn is_symplectic(&self, tol: f64) -> bool {
        symplectic_error(&self.data).is_ok_and(|e| e <= tol)
    }

    /// The time-1 flow exp(J H) of the quadratic Hamiltonian ½ xᵀ H x.
    pub fn from_hamiltonian(h: &Matrix) -> Result<Self, String> {
        let dim = symmetric_dim(h)?;
        let omega = SymplecticForm::new(dim / 2)?;
        let jh = mat_mul(omega.j(), h);
        let norm: f64 = jh.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 100.0 {
            return Err(format!(
                "H is too large ({norm}) for an accurate exponential"
            ));
        }
        let data = mat_exp(&jh).ok_or("the exponential could not be computed")?;
        Ok(Self { data })
    }

    /// Compute the inverse using the symplectic identity: M⁻¹ = −J Mᵀ J.
    /// Only the size and finiteness are checked, not that M is symplectic.
    pub fn inverse(&self) -> Result<SymplecticMatrix, String> {
        let dim = phase_dim(&self.data)?;
        let omega = SymplecticForm::new(dim / 2)?;
        let mt = mat_transpose(&self.data);
        let jmt = mat_mul(omega.j(), &mt);
        let inv = mat_scale(&mat_mul(&jmt, omega.j()), -1.0);
        Ok(SymplecticMatrix { data: inv })
    }

    /// The 2n dimension.
    pub fn dim(&self) -> usize {
        self.data.len()
    }
}

// ── Hamiltonian System ──────────────────────────────────────────────

/// The one-step method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// Explicit Euler, first order, not symplectic.
    Euler,
    /// Momentum implicit, position explicit: first order, symplectic.
    SymplecticEuler,
    /// Generalised Störmer-Verlet: second order, symplectic, time-reversible.
    StormerVerlet,
}

/// A Hamiltonian system defined by H(q, p), with initial conditions.
///
/// The Hamiltonian is encoded as a quadratic form H = ½ xᵀ H x,
/// so ∂H/∂x = Hx, giving Hamilton's equations via J·H.
#[derive(Debug, Clone)]
pub struct HamiltonianSystem {
    pub h: Matrix,
    pub q0: Vector,
    pub p0: Vector,
}

impl HamiltonianSystem {
    /// Create a new Hamiltonian system.
    pub fn new(h: Matrix, q0: Vector, p0: Vector) -> Self {
        Self { h, q0, p0 }
    }

    /// Dimension of configuration space (n).
    fn n(&self) -> usize {
        self.q0.len()
    }

    /// Full state vector [q; p].
    fn initial_state(&self) -> Vector {
        let mut x = self.q0.clone();
        x.extend_from_slice(&self.p0);
        x
    }

    /// Evaluate H at state [q; p]. NaN (not known) on a size mismatch.
    pub fn energy(&self, state: &Vector) -> f64 {
        if self.h.len() != state.len() || self.h.iter().any(|r| r.len() != state.len()) {
            return f64::NAN;
        }
        let hs = mat_vec(&self.h, state);
        0.5 * dot(state, &hs)
    }

    /// An error unless H is symmetric, finite and of size 2n, with n entries
    /// in both `q0` and `p0`, all finite.
    pub fn check(&self) -> Result<(), String> {
        let dim = symmetric_dim(&self.h)?;
        if 2 * self.q0.len() != dim || 2 * self.p0.len() != dim {
            return Err(format!("q0 and p0 must each have length {}", dim / 2));
        }
        if self.q0.iter().chain(&self.p0).any(|v| !v.is_finite()) {
            return Err("the initial state is not finite".into());
        }
        Ok(())
    }

    /// The matrix M of one step, x_{k+1} = M x_k, for x = [q; p].
    pub fn step_matrix(&self, method: Integrator, dt: f64) -> Result<Matrix, String> {
        self.check()?;
        if !dt.is_finite() {
            return Err(format!("step size {dt} is not finite"));
        }
        let n = self.n();
        let block = |r: usize, c: usize| -> Matrix {
            self.h[r..r + n]
                .iter()
                .map(|row| row[c..c + n].to_vec())
                .collect()
        };
        // H = [[A, B], [Bᵀ, C]], so dq/dt = Bᵀq + Cp and dp/dt = -(Aq + Bp).
        let (a, b, bt, c) = (block(0, 0), block(0, n), block(n, 0), block(n, n));
        let identity = mat_identity(2 * n);
        let (q, p) = (identity[..n].to_vec(), identity[n..].to_vec());
        // x + s y
        let plus = |x: &Matrix, s: f64, y: Matrix| mat_add_rect(x, &mat_scale(&y, s));
        // Solve (I + s K) y = r.
        let implicit = |s: f64, k: &Matrix, r: Matrix| {
            solve_linear(&plus(&mat_identity(n), s, k.clone()), &r)
                .ok_or_else(|| format!("the implicit step has no solution at dt = {dt}"))
        };
        let (q1, p1) = match method {
            Integrator::Euler => (
                plus(&q, dt, plus(&mat_mul(&bt, &q), 1.0, mat_mul(&c, &p))),
                plus(&p, -dt, plus(&mat_mul(&a, &q), 1.0, mat_mul(&b, &p))),
            ),
            Integrator::SymplecticEuler => {
                let p1 = implicit(dt, &b, plus(&p, -dt, mat_mul(&a, &q)))?;
                let q1 = plus(&q, dt, plus(&mat_mul(&bt, &q), 1.0, mat_mul(&c, &p1)));
                (q1, p1)
            }
            Integrator::StormerVerlet => {
                let s = 0.5 * dt;
                let half = implicit(s, &b, plus(&p, -s, mat_mul(&a, &q)))?;
                let rhs = plus(&q, s, plus(&mat_mul(&bt, &q), 2.0, mat_mul(&c, &half)));
                let q1 = implicit(-s, &bt, rhs)?;
                let p1 = plus(&half, -s, plus(&mat_mul(&a, &q1), 1.0, mat_mul(&b, &half)));
                (q1, p1)
            }
        };
        Ok(q1.into_iter().chain(p1).collect())
    }

    /// Run `steps` steps. An error for unusable input, or if the state stops
    /// being finite.
    pub fn integrate(
        &self,
        method: Integrator,
        dt: f64,
        steps: usize,
    ) -> Result<Trajectory, String> {
        let m = self.step_matrix(method, dt)?;
        let n = self.n();
        let values = steps.checked_add(1).and_then(|k| k.checked_mul(2 * n));
        if !matches!(values, Some(v) if v <= MAX_VALUES) {
            return Err(format!("trajectory would hold over {MAX_VALUES} numbers"));
        }
        let mut state = self.initial_state();
        let mut points = vec![split_state(&state, n)];
        let mut times = vec![0.0];
        for k in 1..=steps {
            state = mat_vec(&m, &state);
            if state.iter().any(|v| !v.is_finite()) {
                return Err(format!("the state stopped being finite at step {k}"));
            }
            points.push(split_state(&state, n));
            times.push(dt * k as f64);
        }
        Ok(Trajectory { points, times })
    }

    /// Standard (non-symplectic) Euler integrator — for comparison.
    pub fn euler(&self, dt: f64, steps: usize) -> Result<Trajectory, String> {
        self.integrate(Integrator::Euler, dt, steps)
    }

    /// Symplectic Euler integrator (first order).
    ///
    ///   p_{n+1} = p_n - dt * ∂H/∂q(q_n, p_{n+1})
    ///   q_{n+1} = q_n + dt * ∂H/∂p(q_n, p_{n+1})
    pub fn symplectic_euler(&self, dt: f64, steps: usize) -> Result<Trajectory, String> {
        self.integrate(Integrator::SymplecticEuler, dt, steps)
    }

    /// Störmer-Verlet (leapfrog) integrator, second order.
    pub fn stormer_verlet(&self, dt: f64, steps: usize) -> Result<Trajectory, String> {
        self.integrate(Integrator::StormerVerlet, dt, steps)
    }

    /// Alias for Störmer-Verlet.
    pub fn leapfrog(&self, dt: f64, steps: usize) -> Result<Trajectory, String> {
        self.stormer_verlet(dt, steps)
    }
}

fn split_state(state: &Vector, n: usize) -> PhasePoint {
    PhasePoint {
        q: state[..n].to_vec(),
        p: state[n..].to_vec(),
    }
}

fn join_state(q: &Vector, p: &Vector) -> Vector {
    let mut s = q.clone();
    s.extend_from_slice(p);
    s
}

// ── Conservation Verification ───────────────────────────────────────

/// Compute energy drain H(t) − H(0) over a trajectory.
pub fn energy_drain(system: &HamiltonianSystem, traj: &Trajectory) -> Vec<f64> {
    let Some(first) = traj.points.first() else {
        return Vec::new();
    };
    let h0 = system.energy(&join_state(&first.q, &first.p));
    traj.points
        .iter()
        .map(|pt| {
            let state = join_state(&pt.q, &pt.p);
            system.energy(&state) - h0
        })
        .collect()
}

/// max |MᵀJM − J| over the entries: zero for a symplectic matrix. Use
/// [`HamiltonianSystem::step_matrix`] for the matrix of an integrator step.
pub fn symplectic_error(m: &Matrix) -> Result<f64, String> {
    let dim = phase_dim(m)?;
    let omega = SymplecticForm::new(dim / 2)?;
    let mtjm = mat_mul(&mat_mul(&mat_transpose(m), omega.j()), m);
    let mut worst = 0.0_f64;
    for (row, want) in mtjm.iter().zip(omega.j()) {
        for (got, want) in row.iter().zip(want) {
            let e = (got - want).abs();
            if e.is_nan() {
                return Err("the product overflowed".into());
            }
            worst = worst.max(e);
        }
    }
    Ok(worst)
}

/// |det M|: the factor by which the linear map M scales phase-space volume.
/// Volume preservation (1.0) is necessary for symplecticity, not sufficient.
pub fn liouville_volume(m: &Matrix) -> Result<f64, String> {
    let dim = phase_dim(m)?;
    let mut a = m.clone();
    let mut det = 1.0;
    for col in 0..dim {
        let pivot = (col..dim)
            .max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))
            .unwrap_or(col);
        a.swap(col, pivot);
        det *= a[col][col];
        if a[col][col] == 0.0 {
            break;
        }
        let (top, below) = a.split_at_mut(col + 1);
        for row in below {
            let f = row[col] / top[col][col];
            for (x, y) in row.iter_mut().zip(&top[col]).skip(col) {
                *x -= f * y;
            }
        }
    }
    if det.is_finite() {
        Ok(det.abs())
    } else {
        Err("the determinant overflowed".into())
    }
}

// ── Tests ───────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_is_symplectic() {
        let id = SymplecticMatrix::new(mat_identity(4));
        assert!(id.is_symplectic(1e-12));
    }

    #[test]
    fn test_symplectic_form_j_properties() {
        let omega = SymplecticForm::new(2).unwrap(); // 4x4
        let j = omega.j();
        // J^2 = -I
        let j2 = mat_mul(j, j);
        let neg_id = mat_scale(&mat_identity(4), -1.0);
        for i in 0..4 {
            for j_idx in 0..4 {
                assert!((j2[i][j_idx] - neg_id[i][j_idx]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_symplectic_product_orthogonal() {
        let omega = SymplecticForm::new(2).unwrap();
        let e1 = vec![1.0, 0.0, 0.0, 0.0];
        let e2 = vec![0.0, 1.0, 0.0, 0.0];
        // ω(e1, e2) = e1ᵀ J e2 = 0 (both in q-space)
        let prod = omega.symplectic_product(&e1, &e2);
        assert!(prod.abs() < 1e-12);
    }

    #[test]
    fn test_symplectic_product_canonical() {
        let omega = SymplecticForm::new(1).unwrap(); // 2D
        let e1 = vec![1.0, 0.0]; // q₁
        let e3 = vec![0.0, 1.0]; // p₁
                                 // ω(q₁, p₁) = 1
        let prod = omega.symplectic_product(&e1, &e3);
        assert!((prod - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_exp_jh_is_symplectic() {
        // For a simple Hamiltonian H = [[1, 0], [0, 1]] (harmonic oscillator)
        let h = mat_identity(2);
        let s = SymplecticMatrix::from_hamiltonian(&h).unwrap();
        assert!(s.is_symplectic(1e-6));
    }

    #[test]
    fn test_inverse_symplectic() {
        let h = mat_identity(2);
        let s = SymplecticMatrix::from_hamiltonian(&h).unwrap();
        let inv = s.inverse().unwrap();
        // M * M^{-1} ≈ I
        let product = mat_mul(&s.data, &inv.data);
        let id = mat_identity(2);
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (product[i][j] - id[i][j]).abs() < 1e-6,
                    "Product[{}][{}] = {} != {}",
                    i,
                    j,
                    product[i][j],
                    id[i][j]
                );
            }
        }
        // M^{-1} should also be symplectic
        assert!(inv.is_symplectic(1e-6));
    }

    #[test]
    fn test_harmonic_oscillator_energy_conservation() {
        // H = (p² + q²) / 2 → H-matrix = I₂
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let dt = 0.01;
        let steps = 10000;

        let traj = sys.stormer_verlet(dt, steps).unwrap();
        let drain = energy_drain(&sys, &traj);

        // Maximum energy drift should be tiny for symplectic integrator
        let max_drift = drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        let h0 = sys.energy(&join_state(&traj.points[0].q, &traj.points[0].p));
        let relative_drift = max_drift / h0;
        assert!(
            relative_drift < 1e-4,
            "Relative energy drift {} too large",
            relative_drift
        );
    }

    #[test]
    fn test_symplectic_euler_preserves_energy_better_than_euler() {
        // H = (p² + q²) / 2 → H-matrix = I₂
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let dt = 0.01;
        let steps = 5000;

        let euler_traj = sys.euler(dt, steps).unwrap();
        let symp_traj = sys.symplectic_euler(dt, steps).unwrap();

        let euler_drain = energy_drain(&sys, &euler_traj);
        let symp_drain = energy_drain(&sys, &symp_traj);

        let euler_max = euler_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        let symp_max = symp_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

        // Symplectic Euler should preserve energy at least 10x better
        assert!(
            symp_max * 10.0 < euler_max,
            "Symplectic Euler max drift {} not 10x better than Euler {}",
            symp_max,
            euler_max
        );
    }

    #[test]
    fn test_stormer_verlet_preserves_energy_100x_better_than_euler() {
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let dt = 0.01;
        let steps = 5000;

        let euler_traj = sys.euler(dt, steps).unwrap();
        let verlet_traj = sys.stormer_verlet(dt, steps).unwrap();

        let euler_drain = energy_drain(&sys, &euler_traj);
        let verlet_drain = energy_drain(&sys, &verlet_traj);

        let euler_max = euler_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        let verlet_max = verlet_drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);

        assert!(
            verlet_max * 100.0 < euler_max,
            "Störmer-Verlet max drift {} not 100x better than Euler {}",
            verlet_max,
            euler_max
        );
    }

    #[test]
    fn test_phase_space_volume_preserved() {
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let traj = sys.stormer_verlet(0.01, 5000).unwrap();
        assert_eq!(traj.points.len(), 5001);
        let m = sys.step_matrix(Integrator::StormerVerlet, 0.01).unwrap();
        let vol = liouville_volume(&m).unwrap();

        // Volume ratio should be very close to 1.0
        assert!(
            (vol - 1.0).abs() < 0.01,
            "Volume ratio {} too far from 1.0",
            vol
        );
    }

    #[test]
    fn test_leapfrog_alias() {
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let traj1 = sys.stormer_verlet(0.01, 100).unwrap();
        let traj2 = sys.leapfrog(0.01, 100).unwrap();

        for i in 0..traj1.points.len() {
            for j in 0..traj1.points[i].q.len() {
                assert!((traj1.points[i].q[j] - traj2.points[i].q[j]).abs() < 1e-15);
                assert!((traj1.points[i].p[j] - traj2.points[i].p[j]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn test_harmonic_oscillator_orbit() {
        // H = (p² + q²)/2 with q₀=1, p₀=0 → circular orbit
        let h = mat_identity(2);
        let q0 = vec![1.0];
        let p0 = vec![0.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let dt = 0.001;
        let steps = 6283; // ≈ 2π
        let traj = sys.stormer_verlet(dt, steps).unwrap();

        // After one period (≈ 2π), should return close to (1, 0)
        let last = traj.points.last().unwrap();
        assert!(
            (last.q[0] - 1.0).abs() < 0.01,
            "q = {} should be ≈ 1",
            last.q[0]
        );
        assert!(last.p[0].abs() < 0.01, "p = {} should be ≈ 0", last.p[0]);
    }

    #[test]
    fn test_2d_harmonic_oscillator() {
        // Two uncoupled oscillators
        let h = mat_identity(4);
        let q0 = vec![1.0, 0.5];
        let p0 = vec![0.0, 1.0];
        let sys = HamiltonianSystem::new(h, q0, p0);

        let traj = sys.stormer_verlet(0.01, 1000).unwrap();
        let drain = energy_drain(&sys, &traj);
        let max_drift = drain.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        let h0 = sys.energy(&join_state(&traj.points[0].q, &traj.points[0].p));

        assert!(
            max_drift / h0 < 1e-5,
            "2D energy drift too large: {}",
            max_drift / h0
        );
    }

    #[test]
    fn test_exp_jh_with_coupled_hamiltonian() {
        // A non-trivial Hamiltonian
        let h = vec![
            vec![2.0, 0.0, 0.5, 0.0],
            vec![0.0, 1.0, 0.0, 0.3],
            vec![0.5, 0.0, 3.0, 0.0],
            vec![0.0, 0.3, 0.0, 1.5],
        ];
        let s = SymplecticMatrix::from_hamiltonian(&h).unwrap();
        assert!(s.is_symplectic(1e-4), "exp(JH) should be symplectic");
    }
}
