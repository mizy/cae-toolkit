// @entry Native parity path for isothermal full-span velocity-inlet operating points.
// The generated assessment is a seed-dependent result; it does not advertise a rest replay.
use lightweight_cfd::{solver_revision, SteadyRun};
use serde_json::{json, Value};
use std::fs;

async fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("expected case.json seed.f32|- policy.json|-".into());
    }
    let case = fs::read_to_string(&args[0]).map_err(|e| e.to_string())?;
    let policy = if args[2] == "-" {
        String::new()
    } else {
        fs::read_to_string(&args[2]).map_err(|e| e.to_string())?
    };
    let mut values = None;
    if args[1] != "-" {
        let bytes = fs::read(&args[1]).map_err(|e| e.to_string())?;
        if bytes.len() % 4 != 0 {
            return Err("truncated seed".into());
        }
        values = Some(
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>(),
        );
    }
    let mut sim = SteadyRun::from_native_seed(&case, &policy, values.as_deref()).await?;
    while sim.status() == "running" {
        sim.advance().await?;
    }
    let report: Value = serde_json::from_str(&sim.report_json()?).map_err(|e| e.to_string())?;
    let mut assessment = report["steady"].clone();
    assessment["initial_condition"] = json!(if values.is_some() {
        "ai_cfd_volume"
    } else {
        "rest"
    });
    println!(
        "{}",
        json!({"solver_revision":solver_revision(),"status":sim.status(),"steps":sim.accepted_steps(),"assessment":assessment})
    );
    Ok(())
}
fn main() {
    if let Err(e) = pollster::block_on(run()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
