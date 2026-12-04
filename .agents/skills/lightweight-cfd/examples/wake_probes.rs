//! @entry Sample the signed cross-flow at two downstream probes in an accepted transient.
use lightweight_cfd::{FlowCase, Solver, NX, NY, NZ};
use std::{env, fs};

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 7 {
        return Err("usage: wake_probes CASE STEPS X1_M X2_M Y_M Z_M".into());
    }
    let case = FlowCase::parse(&fs::read_to_string(&args[1]).map_err(|e| e.to_string())?)?;
    if case.cell_edges_m.is_some() {
        return Err("these cell probes require a uniform lattice".into());
    }
    let steps: u32 = args[2].parse().map_err(|_| "steps")?;
    let cell = |a: &str, n: u32| -> Result<usize, String> {
        let p = a.parse::<f32>().map_err(|_| "coordinate")?;
        if !(0. ..n as f32 * case.cell_size_m).contains(&p) {
            return Err("outside lattice".into());
        }
        Ok((p / case.cell_size_m).floor() as usize)
    };
    let row = NX as usize * (cell(&args[5], NY)? + NY as usize * cell(&args[6], NZ)?);
    let i = row + cell(&args[3], NX)?;
    let j = row + cell(&args[4], NX)?;
    pollster::block_on(async {
        let mut solver = Solver::from_case(&case).await?;
        let mut step = 0;
        println!("step,time_s,v1_m_s,v2_m_s,max_div_s_inv");
        while step < steps {
            let n = (steps - step).min(8);
            solver
                .advance_batch(case.inlet_speed_m_s, NZ / 2, true, n)
                .await?;
            step += n;
            if step % 16 == 0 || step == steps {
                let f = solver.volume_frame().await?;
                println!(
                    "{step},{:.6},{:.8},{:.8},{:.6}",
                    step as f32 * case.time_step_s,
                    f[4 * i + 1],
                    f[4 * j + 1],
                    f.last().unwrap()
                );
            }
        }
        Ok(())
    })
}
