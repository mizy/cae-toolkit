//! @entry Sample vertical profiles of streamwise velocity in the graded Ahmed wake.
use lightweight_cfd::{FlowCase, Solver, FRAME_FLOATS, NX, NY, NZ};
use std::{env, fs, time::Instant};

fn bracket(centers: &[f32], x: f32) -> Result<(usize, f32), String> {
    let right = centers.partition_point(|&c| c <= x);
    if right == 0 || right == centers.len() {
        return Err("station outside interpolation centres".into());
    }
    let i = right - 1;
    Ok((i, (x - centers[i]) / (centers[right] - centers[i])))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() > 4 {
        return Err(
            "usage: wake_profile [CASE.json [STEPS [FIRST_STEP_EXCLUSIVE [STRIDE]]]]".into(),
        );
    }
    let input = args
        .first()
        .map_or_else(
            || Ok(include_str!("../web/samples/ahmed-25.json").to_owned()),
            fs::read_to_string,
        )
        .map_err(|e| e.to_string())?;
    let positive_steps = |index: usize, default: u32| {
        args.get(index).map_or(Ok(default), |value| {
            value
                .parse::<u32>()
                .map_err(|_| format!("invalid step argument {value}"))
        })
    };
    let steps = positive_steps(1, 16000)?;
    let first = positive_steps(2, 8000)?;
    let stride = positive_steps(3, 80)?;
    if steps <= first || stride == 0 || steps / stride == first / stride {
        return Err("choose a sampling window with at least one positive stride multiple".into());
    }
    let case = FlowCase::parse(&input)?;
    let axes = case.cell_edges_m.as_ref().ok_or("expected graded mesh")?;
    let centers = axes.each_ref().map(|e| {
        e.windows(2)
            .map(|p| (p[0] + p[1]) * 0.5)
            .collect::<Vec<_>>()
    });
    let (k, wz) = bracket(&centers[2], 0.935)?;
    let (i, wx) = bracket(&centers[0], 3.132 + 0.080)?;
    pollster::block_on(async {
        let mut solver = Solver::from_case(&case).await?;
        let timer = Instant::now();
        let mut peak_divergence = 0.0f32;
        let mut peak_transport = 0.0f32;
        println!("step,height_m,u_m_s");
        let mut step = 0;
        while step < steps {
            let count = (steps - step).min(stride - step % stride).min(8);
            let frames = solver
                .advance_batch(case.inlet_speed_m_s, NZ / 2, true, count)
                .await?;
            step += count;
            for frame in frames.chunks_exact(FRAME_FLOATS) {
                peak_divergence = peak_divergence.max(frame[4]);
            }
            // The transport diagnostic exposed by Solver describes the batch endpoint.
            peak_transport = peak_transport.max(solver.momentum_transport_number());
            if step <= first || step % stride != 0 {
                continue;
            }
            let frame = solver.volume_frame().await?;
            for (j, height) in centers[1].iter().enumerate() {
                let at = |x, y, z| frame[4 * (x + NX as usize * (y + NY as usize * z))];
                let row = |z| (1. - wx) * at(i, j, z) + wx * at(i + 1, j, z);
                let u = (1. - wz) * row(k) + wz * row(k + 1);
                println!("{step},{height:.8},{u:.8}");
            }
        }
        eprintln!(
            "{} steps in {:.3} s on {}; peak divergence {:.6} s^-1; peak endpoint transport {:.6}",
            steps,
            timer.elapsed().as_secs_f64(),
            solver.device_description(),
            peak_divergence,
            peak_transport
        );
        Ok(())
    })
}
