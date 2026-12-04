use crate::TankCase;
#[cfg(not(target_arch = "wasm32"))]
pub fn run(cfg: TankCase, options: &[String]) -> Result<(), String> {
    use crate::VofTank;
    use std::{fs, time::Instant};
    let mut steps = 1;
    let mut field = None;
    let mut args = options.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--steps" => {
                steps = args
                    .next()
                    .ok_or("missing steps")?
                    .parse::<u32>()
                    .map_err(|e| e.to_string())?
            }
            "--field" => field = Some(args.next().ok_or("missing field output")?),
            "--json" => {}
            other => return Err(format!("unsupported VOF option {other}")),
        }
    }
    pollster::block_on(async {
        let t = Instant::now();
        let mut s = VofTank::new(cfg.clone()).await?;
        let mut history = vec![s.metrics().clone()];
        while s.metrics().step < steps {
            history.extend(s.advance((steps - s.metrics().step).min(16)).await?);
        }
        if let Some(f) = field {
            fs::write(f, bytemuck::cast_slice(&s.field().await?)).map_err(|e| e.to_string())?;
        }
        println!(
            "{}",
            serde_json::json!({"format":"lightweight-cfd-vof-run-v1","case":cfg,"device":s.adapter(),"revision":crate::REVISION,"gpu_buffer_bytes":s.buffer_bytes(),"wall_s":t.elapsed().as_secs_f64(),"history":history})
        );
        Ok(())
    })
}
