//! @entry Average accepted 3D viewer fields and integrated forces over two sampling windows.
use lightweight_cfd::{solver_revision, FlowCase, Pressure, Solver, MAX_BATCH, NZ};
use serde_json::json;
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
        for window in 0..2 {
            let mut sum = Vec::<f64>::new();
            let mut drag_n = 0.;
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
                        drag_n +=
                            f64::from(frame[frame.len() - 7]) * f64::from(case.domain_size_m()[2]);
                    }
                }
                let field = solver.volume_frame().await?;
                max_div = max_div.max(*field.last().unwrap());
                sum.resize(field.len() - 1, 0.);
                for (a, &v) in sum.iter_mut().zip(&field) {
                    *a += f64::from(v);
                }
            }
            let bytes: Vec<u8> = sum
                .iter()
                .flat_map(|v| ((v / f64::from(samples)) as f32).to_le_bytes())
                .collect();
            fs::write(out.join(format!("window-{window}.f32")), bytes)?;
            summaries.push(json!({"end_step":step,"mean_drag_n":drag_n/f64::from(samples),"max_sampled_div_per_s":max_div}));
            eprintln!("window {} complete at step {}", window + 1, step);
        }
        fs::write(
            out.join("run.json"),
            serde_json::to_vec_pretty(
                &json!({"case":case,"solver_revision":solver_revision(),"field":"little-endian f32, [z,y,x,(u,v,w,p)], SI","start_step":start,"samples_per_window":samples,"stride":stride,"windows":summaries}),
            )?,
        )?;
        Ok(())
    })
}
