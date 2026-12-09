//! @entry Wall-clock phase timing: init, advance_batch, volume_frame, file write. CPU clock only, no GPU kernel claims.
use lightweight_cfd::{FlowCase, Pressure, Solver, FRAME_FLOATS, MAX_BATCH, NZ};
use serde_json::json;
use std::time::Instant;
use std::{env, error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 4 {
        return Err("usage: phase_timing CASE STEPS BATCH FIELD_OUT".into());
    }
    let case = FlowCase::parse(&fs::read_to_string(&args[0])?)?;
    let steps: u32 = args[1].parse()?;
    let batch: u32 = args[2].parse::<u32>()?.clamp(1, MAX_BATCH);
    let learned = case.pressure != Pressure::Baseline;
    let tol = case.max_fractional_volume_imbalance_per_step / case.time_step_s;
    pollster::block_on(async {
        let t = Instant::now();
        let mut solver = Solver::from_case(&case).await?;
        let init_s = t.elapsed().as_secs_f64();
        let (mut accepted, mut calls) = (0u32, 0u32);
        let (mut first_s, mut rest_s) = (0f64, 0f64);
        let (mut sweeps_sum, mut sweeps_max, mut div_max) = (0f64, 0f32, 0f32);
        while accepted < steps {
            let n = (steps - accepted).min(batch);
            let t = Instant::now();
            let frame = solver
                .advance_batch(case.inlet_speed_m_s, NZ / 2, learned, n)
                .await?;
            let dt = t.elapsed().as_secs_f64();
            if calls == 0 { first_s = dt } else { rest_s += dt }
            calls += 1;
            for m in frame.chunks_exact(FRAME_FLOATS) {
                accepted += 1;
                div_max = div_max.max(m[4]);
                sweeps_sum += f64::from(m[5]);
                sweeps_max = sweeps_max.max(m[5]);
            }
        }
        let t = Instant::now();
        let field = solver.volume_frame().await?;
        let frame_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let bytes: Vec<u8> = field.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(&args[3], bytes)?;
        let write_s = t.elapsed().as_secs_f64();
        println!("{}", json!({
            "steps_requested": steps, "steps_accepted": accepted, "batch": batch, "advance_calls": calls,
            "init_s": init_s, "first_call_s": first_s, "later_calls_s": rest_s,
            "later_ms_per_step": if accepted > batch { rest_s * 1e3 / f64::from(accepted - batch.min(accepted)) } else { f64::NAN },
            "volume_frame_s": frame_s, "write_s": write_s,
            "sweeps_mean": sweeps_sum / f64::from(accepted.max(1)), "sweeps_max": sweeps_max,
            "max_div_per_s": div_max, "div_tolerance_per_s": tol, "converged": div_max <= tol,
            "revision": lightweight_cfd::solver_revision()
        }));
        Ok(())
    })
}
