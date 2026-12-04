//! @entry Save phase-fraction snapshots from accepted, unmodified VOF steps.
use lightweight_cfd_vof::{TankCase, VofTank, REVISION};
use std::{env, fs, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [config, directory, stride, frames] = args.as_slice() else {
        return Err("usage: bubble_validation CASE OUTPUT STRIDE FRAME_INTERVALS".into());
    };
    let stride = stride.parse::<u32>()?;
    let frames = frames.parse::<u32>()?;
    if stride == 0 || frames == 0 {
        return Err("stride and frame count must be positive".into());
    }
    frames.checked_mul(stride).ok_or("final step exceeds u32")?;
    let case: TankCase = serde_json::from_slice(&fs::read(config)?)?;
    let out = Path::new(directory);
    fs::create_dir_all(out)?;
    // Readers use the final manifest as the completion marker, including on a retry.
    let manifest = out.join("run.json");
    if manifest.try_exists()? {
        fs::remove_file(&manifest)?;
    }
    pollster::block_on(async {
        let start = Instant::now();
        let mut tank = VofTank::new(case.clone()).await?;
        let mut max_div_dt = 0_f32;
        let mut max_water_error = 0_f64;
        let mut max_courant = 0_f32;
        let mut samples = Vec::new();
        for frame in 0..=frames {
            let end = frame * stride;
            while tank.metrics().step < end {
                for m in tank.advance((end - tank.metrics().step).min(16)).await? {
                    max_div_dt = max_div_dt.max(m.max_div_dt);
                    max_water_error = max_water_error.max(m.water_relative_error.abs());
                    max_courant = max_courant.max(m.max_courant);
                }
            }
            let field = tank.field().await?;
            let alpha: Vec<_> = field[..4 * case.count()]
                .chunks_exact(4)
                .map(|v| v[3])
                .collect();
            let file = format!("alpha-{end:05}.f32");
            fs::write(out.join(&file), bytemuck::cast_slice(&alpha))?;
            samples
                .push(serde_json::json!({"step":end,"time_s":tank.metrics().time_s,"file":file}));
        }
        let report = serde_json::json!({"case":case,"revision":REVISION,"device":tank.adapter(),
            "max_div_dt":max_div_dt,"max_water_relative_error":max_water_error,"max_courant":max_courant,
            "wall_s":start.elapsed().as_secs_f64(),"samples":samples});
        let temporary = out.join("run.json.tmp");
        fs::write(&temporary, serde_json::to_vec_pretty(&report)?)?;
        fs::rename(temporary, &manifest)?;
        Ok::<(), Box<dyn std::error::Error>>(())
    })
}
