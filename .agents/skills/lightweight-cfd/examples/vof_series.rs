//! @entry Export accepted water–air snapshots for trajectory training.
use lightweight_cfd_vof::{TankCase, VofTank};
use std::{env, fs, io::Write, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, case, output, stride, frames] = args.as_slice() else {
        return Err("usage: vof_series CASE DIRECTORY STEPS_PER_FRAME FRAMES".into());
    };
    let case: TankCase = serde_json::from_str(&fs::read_to_string(case)?)?;
    let stride: u32 = stride.parse()?;
    let frames: u32 = frames.parse()?;
    if !(1..=64).contains(&stride) || frames < 2 {
        return Err("expected at least two frames with 1..64 steps per frame".into());
    }
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    pollster::block_on(async {
        let mut tank = VofTank::new(case.clone()).await?;
        let mut history = Vec::with_capacity(frames as usize);
        for index in 0..frames {
            if index > 0 {
                tank.advance(stride).await?;
            }
            let field = tank.field().await?;
            let path = output.join(format!("{index:04}.f32"));
            let mut file = fs::File::create(path.with_extension("partial"))?;
            file.write_all(bytemuck::cast_slice(&field))?;
            drop(file);
            fs::rename(path.with_extension("partial"), path)?;
            history.push(tank.metrics().clone());
        }
        let report = serde_json::json!({
            "case": case,
            "solver_revision": lightweight_cfd_vof::REVISION,
            "device": tank.adapter(),
            "frames": history,
        });
        fs::write(output.join("series.json"), serde_json::to_vec(&report)?)?;
        Ok::<(), Box<dyn std::error::Error>>(())
    })
}
