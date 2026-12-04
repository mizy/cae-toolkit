//! @entry Sample vertical profiles of streamwise velocity in the graded Ahmed wake.
use lightweight_cfd::{FlowCase, Solver, NX, NY, NZ};

fn bracket(centers: &[f32], x: f32) -> Result<(usize, f32), String> {
    let right = centers.partition_point(|&c| c <= x);
    if right == 0 || right == centers.len() {
        return Err("station outside interpolation centres".into());
    }
    let i = right - 1;
    Ok((i, (x - centers[i]) / (centers[right] - centers[i])))
}

fn main() -> Result<(), String> {
    let case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json"))?;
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
        println!("step,height_m,u_m_s");
        for step in (8..=16000).step_by(8) {
            solver
                .advance_batch(case.inlet_speed_m_s, NZ / 2, true, 8)
                .await?;
            if step <= 8000 || step % 80 != 0 {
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
        Ok(())
    })
}
