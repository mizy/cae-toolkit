//! @entry Compare late time windows on an independently voxelized fine uniform grid.
use lightweight_cfd::{solver_revision, FlowCase, Solver, NX, NY, NZ};
use serde_json::json;

fn probes(f: &[f32], mask: &[u32]) -> (f64, f64) {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let mut pressure = [0.; 3];
    let mut share = 0.;
    for (s, base) in [10, 48, 86].into_iter().enumerate() {
        let mut count = 0;
        let (mut flow, mut lower) = (0., 0.);
        for k in 0..nz {
            for j in 0..ny {
                let i = base * nx / 96 + nx * (j + ny * k);
                if mask[i] != 0 || mask[i - 1] != 0 {
                    continue;
                }
                let u = f64::from(f[4 * i] + f[4 * (i - 1)]) / 2.;
                flow += u;
                if j < ny / 2 {
                    lower += u;
                }
                pressure[s] += f64::from(f[4 * i + 3] + f[4 * (i - 1) + 3]) / 2.;
                count += 1;
            }
        }
        pressure[s] /= f64::from(count);
        if s == 1 {
            share = lower / flow;
        }
    }
    (pressure[0] - pressure[2], share)
}

async fn run() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("supply a fine case")?;
    let mut case = FlowCase::parse(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)?;
    if (NX, NY, NZ) != (192, 80, 16) {
        return Err("build with refined-volume".into());
    }
    case.max_fractional_volume_imbalance_per_step = 0.00004 * case.time_step_s;
    let mut solver = Solver::from_case(&case).await?;
    let mask = case.volume_mask();
    let cadence = (0.2 / case.time_step_s).round() as u32;
    let mut step = 0;
    let mut windows = Vec::new();
    for window in [20, 24, 28, 32, 36, 40] {
        let mut values = Vec::new();
        for sample in 1..=10 {
            let target = (5 * window + sample) * cadence;
            while step < target {
                let n = (target - step).min(32);
                solver
                    .advance_batch(case.inlet_speed_m_s, NZ / 2, true, n)
                    .await?;
                step += n;
            }
            values.push(probes(&solver.volume_frame().await?, &mask));
        }
        let dp = values.iter().map(|v| v.0).sum::<f64>() / 10.;
        let share = values.iter().map(|v| v.1).sum::<f64>() / 10.;
        let stationary = windows.last().is_some_and(|old: &serde_json::Value| {
            (old["dp"].as_f64().unwrap() / dp - 1.).abs() <= 0.001
                && (old["share"].as_f64().unwrap() - share).abs() <= 0.0001
        });
        windows.push(json!({"start_s":window,"steps":step,"grid":[NX,NY,NZ],"dp":dp,"share":share,"samples":values,
            "max_div_tolerance":0.00004,"revision":solver_revision()}));
        if stationary {
            println!("{}", json!(windows));
            return Ok(());
        }
    }
    Err(format!("fine windows did not settle: {}", json!(windows)))
}
fn main() {
    if let Err(e) = pollster::block_on(run()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
