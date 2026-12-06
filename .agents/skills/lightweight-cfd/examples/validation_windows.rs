//! @entry Average accepted 3D viewer fields and integrated forces over two sampling windows.
use lightweight_cfd::{
    solver_revision, FlowCase, Pressure, Solver, FRAME_FLOATS, FRAME_LIFT, MAX_BATCH, NZ,
};
use serde_json::json;
use std::io::{BufWriter, Write};
use std::{env, error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(5..=6).contains(&args.len()) {
        return Err("usage: validation_windows CASE OUTDIR START_STEP SAMPLES_PER_WINDOW STRIDE [MAX_DIV_PER_S]".into());
    }
    let mut case = FlowCase::parse(&fs::read_to_string(&args[0])?)?;
    let out = Path::new(&args[1]);
    let mut step = 0;
    let start: u32 = args[2].parse()?;
    let samples: u32 = args[3].parse()?;
    let stride: u32 = args[4].parse()?;
    if samples == 0 || stride == 0 {
        return Err("samples and stride must be positive".into());
    }
    samples
        .checked_mul(2)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| start.checked_add(n))
        .ok_or("sampling schedule exceeds the step counter")?;
    if let Some(div) = args.get(5) {
        case.max_fractional_volume_imbalance_per_step = div.parse::<f32>()? * case.time_step_s;
    }
    fs::create_dir_all(out)?;
    pollster::block_on(async {
        let mut solver = Solver::from_case(&case).await?;
        let mut summaries = Vec::new();
        let span = f64::from(case.domain_size_m()[2]);
        let mut loads = BufWriter::new(fs::File::create(out.join("sampled-loads.csv"))?);
        writeln!(loads, "step,time_s,drag_n,lift_n")?;
        for window in 0..2 {
            let mut sum = Vec::<f64>::new();
            let mut velocity_square_sum = Vec::<[f64; 3]>::new();
            let mut drag_n = 0.;
            let mut lift_n = 0.;
            let mut max_div = 0f32;
            for sample in 1..=samples {
                let target = start + (window * samples + sample) * stride;
                while step < target {
                    let n = (target - step).min(MAX_BATCH);
                    let frame = solver
                        .advance_batch(
                            case.inlet_speed_m_s,
                            NZ / 2,
                            case.pressure != Pressure::Baseline,
                            n,
                        )
                        .await?;
                    step += n;
                    if step == target {
                        let metrics = &frame[frame.len() - FRAME_FLOATS..];
                        let drag = f64::from(metrics[0]) * span;
                        let lift = f64::from(metrics[FRAME_LIFT]) * span;
                        drag_n += drag;
                        lift_n += lift;
                        let time = f64::from(step) * f64::from(case.time_step_s);
                        writeln!(loads, "{step},{time},{drag},{lift}")?;
                    }
                }
                let field = solver.volume_frame().await?;
                max_div = max_div.max(*field.last().unwrap());
                sum.resize(field.len() - 1, 0.);
                velocity_square_sum.resize(sum.len() / 4, [0.; 3]);
                for (a, &v) in sum.iter_mut().zip(&field) {
                    *a += f64::from(v);
                }
                for (cell, squared) in field.chunks_exact(4).zip(&mut velocity_square_sum) {
                    for (total, component) in squared.iter_mut().zip(cell) {
                        *total += f64::from(*component).powi(2);
                    }
                }
            }
            let bytes: Vec<u8> = sum
                .iter()
                .flat_map(|v| ((v / f64::from(samples)) as f32).to_le_bytes())
                .collect();
            fs::write(out.join(format!("window-{window}.f32")), bytes)?;
            let sample_count = f64::from(samples);
            let component_rms: Vec<u8> = velocity_square_sum
                .into_iter()
                .zip(sum.chunks_exact(4))
                .flat_map(|(squared, total)| {
                    std::array::from_fn::<_, 3, _>(|axis| {
                        let variance =
                            squared[axis] / sample_count - (total[axis] / sample_count).powi(2);
                        (variance.max(0.).sqrt() as f32).to_le_bytes()
                    })
                    .into_iter()
                    .flatten()
                })
                .collect();
            fs::write(
                out.join(format!("window-{window}-velocity-rms.f32")),
                component_rms,
            )?;
            summaries.push(json!({
                "end_step": step,
                "mean_drag_n": drag_n / f64::from(samples),
                "mean_lift_n": lift_n / f64::from(samples),
                "max_sampled_div_per_s": max_div
            }));
            loads.flush()?;
            eprintln!("window {} complete at step {}", window + 1, step);
        }
        fs::write(
            out.join("run.json"),
            serde_json::to_vec_pretty(
                &json!({"case":case,"solver_revision":solver_revision(),"field":"little-endian f32, [z,y,x,(u,v,w,p)], SI","velocity_rms":"little-endian f32, [z,y,x,(u,v,w)], velocity standard deviation over each sampled window, m/s","start_step":start,"samples_per_window":samples,"stride":stride,"windows":summaries}),
            )?,
        )?;
        Ok(())
    })
}
