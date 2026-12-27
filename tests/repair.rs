use symplectic_geometry::*;

/// Symmetric H that couples q and p, two degrees of freedom.
fn coupled() -> Vec<Vec<f64>> {
    vec![
        vec![2.0, 0.3, 0.8, 0.1],
        vec![0.3, 1.0, 0.0, -0.6],
        vec![0.8, 0.0, 1.5, 0.2],
        vec![0.1, -0.6, 0.2, 1.0],
    ]
}

fn system(x: &[f64]) -> HamiltonianSystem {
    HamiltonianSystem::new(coupled(), x[..2].to_vec(), x[2..].to_vec())
}

fn end(t: Trajectory) -> Vec<f64> {
    let last = t.points.last().unwrap();
    last.q.iter().chain(&last.p).copied().collect()
}

/// Columns of the step map, found by stepping the unit vectors, must keep
/// the form ω(u, v) = Σ u_q v_p − u_p v_q.
#[test]
fn symplectic_methods_keep_the_form_when_q_and_p_are_coupled() {
    let omega = |u: &[f64], v: &[f64]| u[0] * v[2] + u[1] * v[3] - u[2] * v[0] - u[3] * v[1];
    let unit = |i: usize| {
        (0..4)
            .map(|k| f64::from(u8::from(k == i)))
            .collect::<Vec<_>>()
    };
    for verlet in [false, true] {
        let columns: Vec<Vec<f64>> = (0..4)
            .map(|i| {
                let s = system(&unit(i));
                end(if verlet {
                    s.stormer_verlet(0.1, 1).unwrap()
                } else {
                    s.symplectic_euler(0.1, 1).unwrap()
                })
            })
            .collect();
        for i in 0..4 {
            for j in 0..4 {
                let got = omega(&columns[i], &columns[j]);
                assert!((got - omega(&unit(i), &unit(j))).abs() < 1e-12, "{got}");
            }
        }
    }
}

#[test]
fn verlet_converges_at_second_order_to_runge_kutta() {
    let x0 = [1.0, -0.5, 0.2, 0.7];
    let flow = |x: &[f64]| {
        let g: Vec<f64> = coupled()
            .iter()
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect();
        vec![g[2], g[3], -g[0], -g[1]]
    };
    let add = |x: &[f64], k: &[f64], h: f64| -> Vec<f64> {
        x.iter().zip(k).map(|(a, b)| a + h * b).collect()
    };
    let (mut x, h) = (x0.to_vec(), 1e-3);
    for _ in 0..1000 {
        let k1 = flow(&x);
        let k2 = flow(&add(&x, &k1, h / 2.0));
        let k3 = flow(&add(&x, &k2, h / 2.0));
        let k4 = flow(&add(&x, &k3, h));
        for i in 0..4 {
            x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    let error = |steps: usize| {
        let got = end(system(&x0)
            .stormer_verlet(1.0 / steps as f64, steps)
            .unwrap());
        got.iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let ratio = error(100) / error(200);
    assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
}

#[test]
fn a_rotation_has_no_symplectic_error_and_unit_volume() {
    let (s, c) = 0.7_f64.sin_cos();
    let m = vec![vec![c, s], vec![-s, c]];
    assert!(symplectic_error(&m).unwrap() < 1e-15);
    assert!((liouville_volume(&m).unwrap() - 1.0).abs() < 1e-15);
    let stretch = vec![vec![3.0, 0.0], vec![0.0, 2.0]];
    assert_eq!(symplectic_error(&stretch).unwrap(), 5.0);
    assert_eq!(liouville_volume(&stretch).unwrap(), 6.0);
}

#[test]
fn a_matrix_of_nan_is_not_symplectic() {
    assert!(!SymplecticMatrix::new(vec![vec![f64::NAN; 2]; 2]).is_symplectic(1.0));
    assert!(!SymplecticMatrix::new(Vec::new()).is_symplectic(1.0));
}

#[test]
fn unusable_input_is_an_error() {
    let one = |h| HamiltonianSystem::new(h, vec![1.0], vec![0.0]);
    let ok = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    assert!(one(vec![vec![1.0]]).stormer_verlet(0.1, 1).is_err());
    assert!(one(ok.clone()).stormer_verlet(f64::NAN, 1).is_err());
    assert!(one(ok.clone()).stormer_verlet(0.1, usize::MAX).is_err());
    assert!(one(ok).euler(10.0, 1000).is_err());
    assert!(SymplecticForm::new(usize::MAX).is_err());
    assert!(SymplecticMatrix::from_hamiltonian(&vec![vec![f64::INFINITY; 2]; 2]).is_err());
}

#[test]
fn an_empty_trajectory_drains_nothing() {
    let sys = HamiltonianSystem::new(vec![vec![1.0, 0.0], vec![0.0, 1.0]], vec![1.0], vec![0.0]);
    let none = Trajectory {
        points: vec![],
        times: vec![],
    };
    assert!(energy_drain(&sys, &none).is_empty());
}
