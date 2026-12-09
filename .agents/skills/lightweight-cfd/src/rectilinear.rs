//! Axis-aligned finite-volume metric and coarse pressure correction.
use crate::{FlowCase, GRID_FACTOR, NX, NY, NZ};

impl FlowCase {
    pub fn width(&self, axis: usize, index: usize) -> f32 {
        self.cell_edges_m
            .as_ref()
            .map_or(self.cell_size_m, |e| e[axis][index + 1] - e[axis][index])
    }
    pub fn domain_size_m(&self) -> [f32; 3] {
        std::array::from_fn(|a| {
            self.cell_edges_m
                .as_ref()
                .map_or([NX, NY, NZ][a] as f32 * self.cell_size_m, |e| {
                    *e[a].last().unwrap()
                })
        })
    }
    pub(crate) fn validate_metric(&self) -> Result<(), String> {
        let Some(edges) = &self.cell_edges_m else {
            return Ok(());
        };
        let empty_tunnel =
            self.wind_tunnel.is_some() && matches!(self.geometry, crate::Geometry::Empty);
        if !((self.is_volumetric() || empty_tunnel)
            && self.span == crate::Span::Full
            && self.thermal.is_none()
            && self.initial_flow.is_none()
            && self.inlet != crate::Inlet::Pressure
            && self.pressure == crate::Pressure::Learned)
        {
            return Err("rectilinear flow requires a full isothermal voxel mask or empty wind tunnel, a prescribed velocity inlet and coarse pressure inverse".into());
        }
        for (axis, e) in edges.iter().enumerate() {
            if e.len() != [NX, NY, NZ][axis] as usize + 1
                || e[0] != 0.
                || e.windows(2)
                    .any(|w| !w[1].is_finite() || w[1] - w[0] < self.cell_size_m * (1. - 1e-5))
            {
                return Err(
                    "rectilinear edges must start at zero and increase by at least cell_size_m"
                        .into(),
                );
            }
        }
        Ok(())
    }
}

/// Verify a measured tunnel profile or a masked duct inlet.
/// Return a fluid cell for the duct connectivity audit.
pub(crate) fn validate_axial_inlet(
    case: &FlowCase,
    profile: &[f32],
    mask: Option<&[u32]>,
) -> Result<usize, String> {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let plane = nx * ny;
    if profile.len() != ny * nz {
        return Err("axial inlet profile must contain one multiplier per y,z face".into());
    }
    // A masked duct has a periodic span seam and must keep it in solid cells.
    if mask
        .is_some_and(|mask| mask[..plane].contains(&0) || mask[mask.len() - plane..].contains(&0))
    {
        return Err("axial duct must be separated from the periodic z seam by solid cells".into());
    }
    let mut open_area = 0_f64;
    let mut flux_scale = 0_f64;
    let mut start = None;
    let mut outlet = false;
    for (row, &weight) in profile.iter().enumerate() {
        let inlet = row * nx;
        let area = f64::from(case.width(1, row % ny)) * f64::from(case.width(2, row / ny));
        let open = mask.is_none_or(|mask| mask[inlet] == 0);
        if !weight.is_finite() || (open && weight <= 0.) || (!open && weight != 0.) {
            return Err(
                "axial inlet weights must be positive on open faces and zero on solid faces".into(),
            );
        }
        if open {
            start.get_or_insert(inlet);
            open_area += area;
            flux_scale += area * f64::from(weight);
        }
        outlet |= mask.is_none_or(|mask| mask[inlet + nx - 1] == 0);
    }
    let start = start.ok_or("axial duct has no open inlet faces")?;
    if !outlet {
        return Err("axial duct has no open outlet faces".into());
    }
    if (flux_scale / open_area - 1.).abs() > 1e-5 {
        return Err("open axial inlet profile must have area-weighted mean one".into());
    }
    Ok(start)
}

// R A P on the empty rectangular tunnel. Masked fine sweeps resolve the body.
// R sums cells per coarse tile and averages over span, as in restrict_residual.
pub(crate) fn pressure_table(case: &FlowCase) -> Result<Vec<u8>, String> {
    const N: usize = 60;
    let nx = NX as usize;
    let ny = NY as usize;
    let block = (8 * GRID_FACTOR) as usize;
    let hz = f64::from(case.domain_size_m()[2]) / f64::from(NZ);
    let scale = hz / f64::from(case.cell_size_m);
    let mut basis = vec![[0f64; N]; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            let u = (x as f64 + 0.5) / block as f64 - 0.5;
            let v = (y as f64 + 0.5) / block as f64 - 0.5;
            let taper = ((nx - x) as f64 / (block as f64 / 2. + 0.5)).min(1.);
            for (i, wx) in [(0, 1. - (u - u.floor())), (1, u - u.floor())] {
                for (j, wy) in [(0, 1. - (v - v.floor())), (1, v - v.floor())] {
                    let k = (u.floor() as i32 + i).clamp(0, 11)
                        + 12 * (v.floor() as i32 + j).clamp(0, 4);
                    basis[x + nx * y][k as usize] += wx * wy * taper;
                }
            }
        }
    }
    let mut m = vec![[0f64; 2 * N]; N];
    for y in 0..ny {
        for x in 0..nx {
            let i = x + nx * y;
            let g = x / block + 12 * (y / block);
            let hx = f64::from(case.width(0, x));
            let hy = f64::from(case.width(1, y));
            for (enabled, j, side, area, dist) in [
                (
                    (x + 1) % block == 0 && x + 1 < nx,
                    i + 1,
                    1,
                    hy,
                    (hx + f64::from(case.width(0, (x + 1).min(nx - 1)))) * 0.5,
                ),
                (
                    (y + 1) % block == 0 && y + 1 < ny,
                    i + nx,
                    12,
                    hx,
                    (hy + f64::from(case.width(1, (y + 1).min(ny - 1)))) * 0.5,
                ),
            ] {
                if enabled {
                    for k in 0..N {
                        let flux = (basis[j][k] - basis[i][k]) * scale * area / dist;
                        m[g][k] += flux;
                        m[g + side][k] -= flux;
                    }
                }
            }
            if x + 1 == nx {
                for k in 0..N {
                    m[g][k] -= basis[i][k] * scale * hy / hx;
                }
            }
        }
    }
    for i in 0..N {
        m[i][N + i] = 1.;
    }
    for k in 0..N {
        let pivot = (k..N)
            .max_by(|&a, &b| m[a][k].abs().total_cmp(&m[b][k].abs()))
            .unwrap();
        m.swap(k, pivot);
        let d = m[k][k];
        if d.abs() < 1e-12 {
            return Err("singular rectilinear coarse pressure operator".into());
        }
        for x in &mut m[k] {
            *x /= d;
        }
        let row = m[k];
        for (j, r) in m.iter_mut().enumerate() {
            if j != k {
                let f = r[k];
                for i in 0..2 * N {
                    r[i] -= f * row[i];
                }
            }
        }
    }
    let mut table: Vec<f32> = m
        .iter()
        .flat_map(|r| r[N..].iter().map(|x| *x as f32))
        .collect();
    for (a, n) in [nx, ny, NZ as usize].into_iter().enumerate() {
        for i in 0..n {
            table.push(case.width(a, i));
        }
    }
    if let Some(profile) = &case.axial_inlet_profile {
        table.extend_from_slice(profile);
        let open_area: f64 = profile
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 0.)
            .map(|(row, _)| f64::from(case.width(1, row % ny)) * f64::from(case.width(2, row / ny)))
            .sum();
        table.push(open_area as f32);
    } else if case.inlet == crate::Inlet::Parabolic {
        table.extend((0..ny).map(|j| case.parabolic_inlet_speed(j, 1.)));
    }
    Ok(bytemuck::cast_slice(&table).to_vec())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{Geometry, Kernel, Solver, Span, Turbulence, Wall};

    fn graded_shear_case() -> FlowCase {
        let sizes = [NX, NY, NZ];
        let axes = std::array::from_fn(|axis| {
            (0..sizes[axis])
                .scan(0., |end, i| {
                    *end += if axis == 1 {
                        [0.012, 0.016, 0.02, 0.04, 0.07][i.min(4) as usize]
                    } else {
                        0.012
                    };
                    Some(*end)
                })
                .collect::<Vec<_>>()
        });
        FlowCase {
            cell_edges_m: Some(axes.map(|axis| std::iter::once(0.).chain(axis).collect())),
            cell_size_m: 0.01,
            geometry: Geometry::VoxelBody {
                solid_runs: vec![[NX * (NY / 2) + NX / 2, 1]],
            },
            time_step_s: 0.001,
            kinematic_viscosity_m2_s: 0.000015,
            span: Span::Full,
            wall: Wall::Ground,
            ..Default::default()
        }
    }

    #[test]
    fn graded_parabolic_inlet_preserves_the_prescribed_mean_flux() {
        let mut case = graded_shear_case();
        case.inlet = crate::Inlet::Parabolic;
        case.validate().unwrap();
        let mean = 0.2;
        let flux: f32 = (0..NY as usize)
            .map(|j| case.parabolic_inlet_speed(j, mean) * case.width(1, j))
            .sum();
        assert!((flux / case.domain_size_m()[1] - mean).abs() < 1e-6);
    }

    #[test]
    fn smagorinsky_case_is_opt_in_and_validated() {
        let mut case = graded_shear_case();
        let to_json = |case: &FlowCase| serde_json::to_string(case).unwrap();
        assert!(!to_json(&case).contains("turbulence"));
        for coefficient in [0., -0.1, 1.01, f32::INFINITY] {
            case.turbulence = Some(Turbulence::Smagorinsky { coefficient });
            assert!(case.validate().unwrap_err().contains("coefficient"));
        }
        case.turbulence = Some(Turbulence::Smagorinsky { coefficient: 0.17 });
        assert_eq!(FlowCase::parse(&to_json(&case)).unwrap(), case);
        case.cell_edges_m = None;
        assert!(case.validate().unwrap_err().contains("rectilinear"));
    }

    async fn predict(solver: &Solver, field: &[[f32; 4]], index: u64) -> [f32; 4] {
        use wgpu::BufferUsages as U;
        solver
            .queue
            .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(field));
        let read = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("manufactured predictor sample"),
            size: 16,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = solver.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&solver.error, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &solver.bind, &[]);
            if solver.case.turbulence.is_some() {
                solver.dispatch(&mut pass, Kernel::PrepareSgs);
            }
            solver.dispatch(&mut pass, Kernel::Predict);
        }
        {
            // Predict owns no separate persistent state. Its workspace is the
            // second entry of the flow binding and is copied only in test builds.
            encoder.copy_buffer_to_buffer(&solver.test_predicted, 16 * index, &read, 0, 16);
        }
        solver.queue.submit([encoder.finish()]);
        solver
            .download_floats(&read, 16)
            .await
            .unwrap()
            .try_into()
            .unwrap()
    }

    #[test]
    fn graded_ground_uses_two_unequal_strip_averages_for_wall_shear() {
        pollster::block_on(async {
            let case = FlowCase {
                wall_flux: crate::WallFlux::Quadratic,
                ..graded_shear_case()
            };
            let solver = Solver::from_case(&case).await.unwrap();
            let y = &case.cell_edges_m.as_ref().unwrap()[1];
            let field: Vec<_> = (0..NX * NY * NZ)
                .map(|i| {
                    let j = (i / NX % NY) as usize;
                    let (a, b) = (y[j], y[j + 1]);
                    // Exact strip average of u = 2y + 3y².
                    [a + b + a * a + a * b + b * b, 0., 0., 0.]
                })
                .collect();
            let i = 3 * NX as usize / 4;
            let got = predict(&solver, &field, i as u64).await[0];
            let h = y[1];
            let top_gradient = (field[i + NX as usize][0] - field[i][0]) / (y[2] * 0.5);
            let expected = field[i][0]
                + case.time_step_s * case.kinematic_viscosity_m2_s * (top_gradient - 2.) / h;
            assert!((got - expected).abs() < 2e-9, "{got} vs {expected}");
        });
    }

    #[test]
    fn smagorinsky_gpu_graded_shear_and_rigid_rotation() {
        pollster::block_on(async {
            let case = graded_shear_case();
            let baseline = Solver::from_case(&case).await.unwrap();
            let cs = 0.3;
            let les_case = FlowCase {
                turbulence: Some(Turbulence::Smagorinsky { coefficient: cs }),
                ..case.clone()
            };
            let mut les = Solver::from_case(&les_case).await.unwrap();
            let axes = case.cell_edges_m.as_ref().unwrap();
            let centre = |axis: usize, i: usize| 0.5 * (axes[axis][i] + axes[axis][i + 1]);
            let nx = NX as usize;
            let ny = NY as usize;
            let strain = 50.;
            let velocity = |i: usize, rotating: bool| {
                let x = i % nx;
                let y = i / nx % ny;
                [
                    strain * centre(1, y),
                    if rotating { -strain * centre(0, x) } else { 0. },
                    0.,
                    0.,
                ]
            };
            let n = (NX * NY * NZ) as usize;
            let x = nx / 3;
            let z = NZ as usize / 2;
            let index = |y| (x + nx * (y + ny * z)) as u64;
            let shear: Vec<_> = (0..n).map(|i| velocity(i, false)).collect();
            let h = |y| f64::from(case.width(1, y));
            let eta = |y, scale: f64| {
                let volume = f64::from(case.width(0, x) * case.width(2, z)) * h(y);
                (f64::from(cs) * volume.cbrt()).powi(2) * f64::from(strain) * scale
            };
            let stress = |j, scale| {
                f64::from(strain) * (h(j + 1) * eta(j, scale) + h(j) * eta(j + 1, 1.))
                    / (h(j) + h(j + 1))
            };
            for (j, low, high) in [(0, 0., stress(0, 0.5)), (3, stress(2, 1.), stress(3, 1.))] {
                let a = predict(&baseline, &shear, index(j)).await;
                let b = predict(&les, &shear, index(j)).await;
                let expected = f64::from(case.time_step_s) * (high - low) / h(j);
                let actual = f64::from(b[0]) - f64::from(a[0]);
                assert!(expected.abs() > 1e-4);
                assert!(
                    (actual - expected).abs() < 2e-6,
                    "row {j}: actual {actual}, expected {expected}"
                );
            }
            let rotation: Vec<_> = (0..n).map(|i| velocity(i, true)).collect();
            let a = predict(&baseline, &rotation, index(3)).await;
            let b = predict(&les, &rotation, index(3)).await;
            assert_eq!(a, b);

            // Runtime velocities can exceed the prescribed inlet limit. A
            // rejected speculative batch must restore the previous state.
            let unstable: Vec<_> = (0..n).map(|i| [50. * shear[i][0], 0., 0., 0.]).collect();
            let prior = predict(&les, &unstable, index(3)).await;
            let error = les
                .advance_batch(case.inlet_speed_m_s, NZ / 2, true, 2)
                .await
                .unwrap_err();
            assert!(
                error.contains("step 0 was the last accepted step"),
                "{error}"
            );
            assert!(
                error.contains("CFL plus molecular and SGS diffusion"),
                "{error}"
            );
            let read = les.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("restored velocity sample"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = les.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&les.velocity, 16 * index(3), &read, 0, 16);
            les.queue.submit([encoder.finish()]);
            let restored = les.download_floats(&read, 16).await.unwrap();
            assert_eq!(restored, unstable[index(3) as usize]);
            assert_ne!(prior, unstable[index(3) as usize]);
        });
    }
}
