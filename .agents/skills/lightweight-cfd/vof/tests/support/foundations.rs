//! Exact-field diagnostics on the native production step. Only the prescribed initial
//! velocities and the instantaneous velocity reversal need access to the GPU buffer.
use super::{MomentumScheme, TankCase, VofTank, REVISION};
use serde_json::{json, Value};
use std::f64::consts::TAU;

async fn evolve(tank: &mut VofTank, steps: u32) -> (f64, f32) {
    let mut remaining = steps;
    let mut water_error = 0.0_f64;
    let mut div_dt = 0.0_f32;
    while remaining > 0 {
        let batch = remaining.min(16);
        for m in tank.advance(batch).await.unwrap() {
            water_error = water_error.max(m.water_relative_error.abs());
            div_dt = div_dt.max(m.max_div_dt);
        }
        remaining -= batch;
    }
    (water_error, div_dt)
}

async fn velocity_wave(n: u32, speed: f64, dt: f32, scheme: MomentumScheme) -> Value {
    let mut c: TankCase =
        serde_json::from_str(include_str!("../../../web/samples/vof-transport.json")).unwrap();
    c.grid = [n, 8, 8];
    c.size_m = [1.0, 0.25, 0.25];
    c.water_box_m = [[0.; 3], c.size_m];
    c.dt_s = dt;
    c.air_density = 1.0;
    c.water_density = 1.0;
    let nu = 0.002;
    c.air_viscosity_pa_s = nu as f32;
    c.water_viscosity_pa_s = nu as f32;
    c.initial_velocity = [speed as f32, 0.0, 0.0];
    c.momentum_scheme = scheme;
    let mut tank = VofTank::new(c.clone()).await.unwrap();
    let x = |i: usize| ((i % n as usize) as f64 + 0.5) / f64::from(n);
    let k = 2.0 * TAU; // two wavelengths in the periodic 1 m box
    let wave = |x: f64, t: f64| 0.15 * (k * (x - speed * t)).sin() * (-nu * k * k * t).exp();
    let (mut field, _) = c.initial();
    for (i, v) in field.iter_mut().enumerate() {
        v[2] = wave(x(i), 0.0) as f32;
    }
    tank.queue
        .write_buffer(&tank.a, 0, bytemuck::cast_slice(&field));
    let steps = (0.5 / dt).round() as u32;
    let t = f64::from(steps) * f64::from(dt);
    let (_, div) = evolve(&mut tank, steps).await;
    let result = tank.field().await.unwrap();
    let mut diff = 0.0;
    let mut norm = 0.0;
    let mut fundamental = [0., 0.];
    for (i, v) in result[..4 * c.count()].chunks_exact(4).enumerate() {
        let exact = wave(x(i), t);
        let w = f64::from(v[2]);
        diff += (w - exact).powi(2);
        norm += exact.powi(2);
        fundamental[0] += w * (k * x(i)).sin();
        fundamental[1] += w * (k * x(i)).cos();
    }
    let amplitude = 2.0 * fundamental[0].hypot(fundamental[1]) / c.count() as f64;
    let exact_amp = 0.15 * (-nu * k * k * t).exp();
    // Fourier amplitude of one donor-cell sweep followed by explicit central diffusion.
    let dx = 1.0 / f64::from(n);
    let theta = k * dx;
    let courant = speed.abs() * f64::from(dt) / dx;
    let upwind_gain = (1.0 - courant + courant * theta.cos()).hypot(courant * theta.sin());
    let diffusion_gain = 1.0 - 4.0 * nu * f64::from(dt) / dx.powi(2) * (theta * 0.5).sin().powi(2);
    let discrete_amp = 0.15 * (upwind_gain * diffusion_gain).powi(steps as i32);
    assert!(amplitude.is_finite() && diff.is_finite());
    json!({"nx":n, "momentum_scheme":scheme, "upwind_discrete_amplitude_m_s":discrete_amp, "speed_m_s":speed,"dt_s":dt,"time_s":t,"wavelength_m":0.5,
           "nu_m2_s":nu,"exact_amplitude_m_s":exact_amp,"amplitude_m_s":amplitude,
           "relative_velocity_l2":(diff/norm).sqrt(),"max_div_dt":div,"device":tank.adapter()})
}

#[test]
fn limited_momentum_transports_a_velocity_wave_in_either_direction() {
    pollster::block_on(async {
        for speed in [-0.5, 0.5] {
            let first = velocity_wave(64, speed, 1. / 1024., MomentumScheme::Upwind).await;
            let second = velocity_wave(64, speed, 1. / 1024., MomentumScheme::MusclMinmod).await;
            let amplitude = first["amplitude_m_s"].as_f64().unwrap();
            let donor_cell = first["upwind_discrete_amplitude_m_s"].as_f64().unwrap();
            assert!((amplitude - donor_cell).abs() < 1e-5);
            assert!(
                second["relative_velocity_l2"].as_f64().unwrap() < 0.05,
                "{second}"
            );
        }
    });
}

#[test]
fn periodic_water_air_slab_conserves_transverse_momentum() {
    pollster::block_on(async {
        let mut c: TankCase =
            serde_json::from_str(include_str!("../../../web/samples/vof-transport.json")).unwrap();
        c.water_box_m = [[0.204, 0., 0.], [0.506, c.size_m[1], c.size_m[2]]];
        let (mut cells, _) = c.initial();
        let [nx, ny, nz] = c.grid.map(|v| v as usize);
        for (i, cell) in cells.iter_mut().enumerate() {
            let x = ((i % nx) as f64 + 0.5) / nx as f64;
            cell[2] = (0.15 * (TAU * x).sin()) as f32;
        }
        let mut tank = VofTank::new(c.clone()).await.unwrap();
        tank.queue
            .write_buffer(&tank.a, 0, bytemuck::cast_slice(&cells));
        let momentum = |field: &[f32]| {
            (0..c.count())
                .map(|i| {
                    let next_z = (i + nx * ny) % (nx * ny * nz);
                    let alpha =
                        0.5 * (f64::from(field[4 * i + 3]) + f64::from(field[4 * next_z + 3]));
                    let density = f64::from(c.air_density)
                        + f64::from(c.water_density - c.air_density) * alpha;
                    density * f64::from(field[4 * i + 2])
                })
                .sum::<f64>()
        };
        // Cell volume is constant and cancels in the relative integral.
        let initial = momentum(bytemuck::cast_slice(&cells));
        tank.advance(60).await.unwrap();
        let final_momentum = momentum(&tank.field().await.unwrap());
        assert!((final_momentum / initial - 1.).abs() < 1e-5);
    });
}

async fn reversed_shear(n: u32) -> Value {
    let mut c: TankCase =
        serde_json::from_str(include_str!("../../../web/samples/vof-degas.json")).unwrap();
    c.grid = [n; 3];
    c.size_m = [1.; 3];
    c.water_box_m = [[0.; 3], [1.0, 0.875, 1.0]];
    c.entrainment = Some(
        serde_json::from_value(json!({"monitor_height_m":0.75,
        "air_pockets":[{"center_m":[0.5,0.5,0.5],"radius_m":0.125}]}))
        .unwrap(),
    );
    c.gravity_y = 0.;
    c.water_viscosity_pa_s = 0.;
    c.air_viscosity_pa_s = 0.;
    c.periodic_xz = true;
    c.dt_s = 0.375 / n as f32;
    let mut tank = VofTank::new(c.clone()).await.unwrap();
    let (mut start, _) = c.initial();
    let mut gas0 = 0.;
    let row = |i: usize| (i / n as usize) % n as usize;
    let submerged = |i: usize| row(i) < (3 * n / 4) as usize;
    for (i, v) in start.iter_mut().enumerate() {
        let layer_y = (row(i) as f64 + 0.5) / f64::from(n);
        let u = (TAU * layer_y).sin() as f32;
        v[0] = u;
        v[2] = 0.5 * u;
        if submerged(i) {
            gas0 += 1.0 - f64::from(v[3]);
        }
    }
    tank.queue
        .write_buffer(&tank.a, 0, bytemuck::cast_slice(&start));
    let mut phase_error = Vec::new();
    let mut gas_drift = Vec::new();
    let mut max_water_error = 0.0_f64;
    let mut max_div = 0.0_f32;
    let mut max_speed_error = 0.0_f32;
    for half in 0..2 {
        let (water, div) = evolve(&mut tank, n).await;
        max_water_error = max_water_error.max(water);
        max_div = max_div.max(div);
        let mut result = tank.field().await.unwrap();
        let mut diff = 0.;
        let mut gas = 0.;
        let sign = if half == 0 { 1.0 } else { -1.0 };
        for (i, v) in result[..4 * c.count()].chunks_exact_mut(4).enumerate() {
            assert!((0.0..=1.0).contains(&v[3]));
            if submerged(i) {
                gas += 1. - f64::from(v[3]);
                diff += (f64::from(v[3]) - f64::from(start[i][3])).abs();
            }
            for k in 0..3 {
                max_speed_error = max_speed_error.max((v[k] - sign * start[i][k]).abs());
                v[k] = -v[k];
            }
        }
        phase_error.push(diff / gas0);
        gas_drift.push(gas / gas0 - 1.0);
        if half == 0 {
            tank.queue
                .write_buffer(&tank.a, 0, bytemuck::cast_slice(&result[..4 * c.count()]));
        }
    }
    json!({"grid":c.grid,"dt_s":c.dt_s,"half_steps":n,"half_time_s":0.375,
           "initial_gas_cells":gas0,"midpoint_l1_change_over_gas":phase_error[0],
           "return_l1_error_over_gas":phase_error[1],"relative_gas_drift_mid_end":gas_drift,
           "max_water_error":max_water_error,"max_div_dt":max_div,
           "max_speed_error_m_s":max_speed_error,"device":tank.adapter()})
}

// A standing interfacial gravity wave, periodic x/z, impermeable bottom and
// atmospheric pressure at the vent. No capillarity or molecular viscosity.
async fn gravity_wave(n: u32) -> Result<Value, String> {
    let mut c: TankCase =
        serde_json::from_str(include_str!("../../../web/samples/vof-rest.json")).unwrap();
    c.grid = [n, 3 * n / 4, 4];
    c.size_m = [1., 0.75, 0.125];
    c.water_box_m = [[0.; 3], [1., 0.375, 0.125]];
    c.water_viscosity_pa_s = 0.;
    c.air_viscosity_pa_s = 0.;
    c.periodic_xz = true;
    let depth = 0.375_f64;
    let amp = 0.01;
    let density_water = f64::from(c.water_density);
    let density_air = f64::from(c.air_density);
    let kd = TAU * depth;
    let omega = (-f64::from(c.gravity_y) * TAU * (density_water - density_air)
        / (density_water / kd.tanh() + density_air * kd.tanh()))
    .sqrt();
    let period = TAU / omega;
    c.dt_s = (period / 256.) as f32;
    let mut tank = VofTank::new(c.clone()).await?;
    let (mut cells, _) = c.initial();
    let nx = n as usize;
    let ny = c.grid[1] as usize;
    let h = 1. / f64::from(n);
    let mode: Vec<_> = (0..nx)
        .map(|i| (TAU * (i as f64 + 0.5) * h).cos())
        .collect();
    for (i, v) in cells.iter_mut().enumerate() {
        let x0 = (i % nx) as f64 * h;
        let y0 = (i / nx % ny) as f64 * h;
        let fraction = (0..64)
            .map(|q| {
                let x = x0 + (q as f64 + 0.5) * h / 64.;
                ((depth + amp * (TAU * x).cos() - y0) / h).clamp(0., 1.)
            })
            .sum::<f64>()
            / 64.;
        v[3] = fraction as f32;
    }
    tank.queue
        .write_buffer(&tank.a, 0, bytemuck::cast_slice(&cells));
    let mut samples = Vec::new();
    for sample in 0..=128 {
        if sample != 0 {
            tank.advance(4).await?;
        }
        let field = tank.field().await?;
        let moment: f64 = field[..4 * c.count()]
            .chunks_exact(4)
            .enumerate()
            .map(|(i, v)| mode[i % nx] * f64::from(v[3]))
            .sum();
        samples.push(2. * h * moment / f64::from(n * c.grid[2]));
    }
    let crossings: Vec<_> = samples
        .windows(2)
        .enumerate()
        .filter(|(_, v)| v[0] > 0. && v[1] <= 0.)
        .map(|(i, v)| (i as f64 + v[0] / (v[0] - v[1])) * 4. * f64::from(c.dt_s))
        .collect();
    let measured = if crossings.len() >= 2 {
        Some(crossings[1] - crossings[0])
    } else {
        None
    };
    let rms = (samples
        .iter()
        .enumerate()
        .map(|(i, v)| (v / samples[0] - (omega * (4 * i) as f64 * f64::from(c.dt_s)).cos()).powi(2))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt();
    Ok(
        json!({"grid":c.grid,"dt_s":c.dt_s,"tolerance":c.max_div_dt,"linear_period_s":period,
        "measured_period_s":measured,"amplitude_at_one_linear_period_over_initial":samples[64]/samples[0],
        "relative_waveform_rms":rms,"sample_every_steps":4,"mode_height_m":samples,
        "device":tank.adapter()}),
    )
}

// @entry Write inspectable measurements without imposing a product-wide tolerance.
#[test]
#[ignore = "multi-grid accuracy study on a native GPU"]
fn measure_foundations() {
    let report = pollster::block_on(async {
        let mut waves = Vec::new();
        for &speed in &[0., 0.5] {
            for n in [32, 64, 128] {
                waves.push(velocity_wave(n, speed, 1. / 1024., MomentumScheme::default()).await);
            }
        }
        waves.push(velocity_wave(64, 0.5, 1. / 2048., MomentumScheme::default()).await);
        let mut spheres = Vec::new();
        for n in [24, 32, 48, 64] {
            spheres.push(reversed_shear(n).await);
        }
        let mut standing = Vec::new();
        for n in [32, 64, 96] {
            standing.push(
                gravity_wave(n)
                    .await
                    .unwrap_or_else(|reason| json!({"nx":n,"error":reason})),
            );
        }
        json!({"revision":REVISION,"velocity_wave":waves,"reversed_shear":spheres,"gravity_wave":standing})
    });
    let data = serde_json::to_string_pretty(&report).unwrap();
    if let Some(path) = std::env::var_os("CFD_FOUNDATION_REPORT") {
        std::fs::write(path, format!("{data}\n")).unwrap();
    } else {
        println!("{data}");
    }
    for result in report["gravity_wave"].as_array().unwrap() {
        assert!(result.get("error").is_none(), "{result}");
        assert!(result["measured_period_s"].is_number(), "{result}");
    }
}
