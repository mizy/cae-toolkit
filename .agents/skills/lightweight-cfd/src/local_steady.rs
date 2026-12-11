use super::LocalMac;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Policy {
    window_s: f64,
    minimum_time_s: f64,
    max_steps: u32,
    max_wall_s: f64,
    consecutive_windows: usize,
    relative_change: f64,
    velocity_absolute_m_s: f64,
    pressure_absolute_pa: f64,
    flow_absolute_m3_s: f64,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            window_s: 0.02,
            minimum_time_s: 0.,
            max_steps: 20_000,
            max_wall_s: 60.,
            consecutive_windows: 3,
            relative_change: 0.005,
            velocity_absolute_m_s: 1e-4,
            pressure_absolute_pa: 1e-3,
            flow_absolute_m3_s: 1e-6,
        }
    }
}

#[derive(Serialize)]
struct Window {
    start_step: u32,
    end_step: u32,
    samples: u32,
    complete: bool,
    velocity_pressure_inlet_outlet_change: [f64; 4],
    allowed_change: [f64; 4],
}

#[cfg(target_arch = "wasm32")]
pub(super) fn clock_s() -> f64 {
    use wasm_bindgen::prelude::wasm_bindgen;
    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = performance, js_name = now)]
        fn performance_now() -> f64;
    }
    performance_now() / 1000.
}

#[cfg(not(target_arch = "wasm32"))]
fn clock_s() -> f64 {
    use std::{sync::OnceLock, time::Instant};
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn measure(anchor: &[f32], current: &[f32], outlet_pressure: f64,
           changes: &mut [f64; 4], scales: &mut [f64; 4]) {
    let cells = current.len() - 4;
    let norm = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
    for (a, b) in anchor[..cells].chunks_exact(4).zip(current[..cells].chunks_exact(4)) {
        let va: [f64; 3] = std::array::from_fn(|i| f64::from(a[i]));
        let vb: [f64; 3] = std::array::from_fn(|i| f64::from(b[i]));
        changes[0] = changes[0].max(norm(std::array::from_fn(|i| vb[i]-va[i])));
        scales[0] = scales[0].max(norm(va)).max(norm(vb));
        let pa = f64::from(a[3]) - outlet_pressure;
        let pb = f64::from(b[3]) - outlet_pressure;
        changes[1] = changes[1].max((pb-pa).abs());
        scales[1] = scales[1].max(pa.abs()).max(pb.abs());
    }
    for (channel, port) in [(2, cells), (3, cells+2)] {
        let a = f64::from(anchor[port]);
        let b = f64::from(current[port]);
        changes[channel] = changes[channel].max((b-a).abs());
        scales[channel] = scales[channel].max(a.abs()).max(b.abs());
    }
}

impl LocalMac {
    /// @entry Run a fixed-condition local solve with sampled steady-field confirmation.
    pub async fn settle_json(&mut self, policy_json: &str, setup_elapsed_s: f64) -> Result<String, String> {
        if self.case.adaptive_time_step.is_some() {
            return Err("adaptive_time_step controls transient physical time, not steady pseudo-time".into());
        }
        let policy: Policy = serde_json::from_str(policy_json).map_err(|e| e.to_string())?;
        let dt = f64::from(self.case.time_step_s);
        let steps = |seconds: f64| {
            let ratio = seconds / dt;
            let nearest = ratio.round();
            if (nearest-ratio).abs() <= ratio * f64::from(f32::EPSILON) { nearest } else { ratio.ceil() }
        };
        let window_steps = steps(policy.window_s);
        let absolute = [policy.velocity_absolute_m_s, policy.pressure_absolute_pa,
                        policy.flow_absolute_m3_s, policy.flow_absolute_m3_s];
        if self.accepted_steps() != 0 || policy.max_steps == 0 || policy.consecutive_windows < 2 ||
            !(4. ..=f64::from(u32::MAX)).contains(&window_steps) ||
            !policy.minimum_time_s.is_finite() || policy.minimum_time_s < 0. ||
            !setup_elapsed_s.is_finite() || setup_elapsed_s < 0. ||
            !(0. ..=300.).contains(&policy.max_wall_s) || policy.max_wall_s == 0. ||
            !(0. ..=1.).contains(&policy.relative_change) ||
            absolute.iter().any(|a| !a.is_finite() || *a <= 0.) {
            return Err("invalid local steady policy or solver already advanced".into());
        }
        let window_steps = window_steps as u32;
        let x = &self.case.cell_edges_m[0];
        let inlet = f64::from(self.case.inlet_speed_m_s);
        let transit = if inlet > 0. { (f64::from(x[x.len()-1])-f64::from(x[0]))/inlet } else { 0. };
        let warmup_steps = (steps(transit) as u32).saturating_add(self.case.inlet_ramp_steps)
            .max(steps(policy.minimum_time_s) as u32);
        let start_time = clock_s();
        let elapsed = || setup_elapsed_s+clock_s()-start_time;
        let mut status = "budget_exhausted";
        for _ in 0..warmup_steps.min(policy.max_steps) {
            if elapsed() >= policy.max_wall_s { status = "wall_budget_exhausted"; break; }
            self.advance().await?;
        }
        let mut consecutive = VecDeque::new();
        let mut windows = VecDeque::new();
        if status != "wall_budget_exhausted" && self.accepted_steps() < policy.max_steps {
            let stride = window_steps.div_ceil(4);
            let mut current = self.read_cells_and_ports().await?;
            'monitor: while self.accepted_steps() < policy.max_steps {
                let start = self.accepted_steps();
                let length = window_steps.min(policy.max_steps-start);
                let mut changes = [0.;4];
                let mut scales = [0.;4];
                let mut samples = 0;
                let anchor = current;
                current = Vec::new();
                for i in 1..=length {
                    if elapsed() >= policy.max_wall_s {
                        status = "wall_budget_exhausted";
                        break 'monitor;
                    }
                    self.advance().await?;
                    if i % stride == 0 || i == length {
                        current = self.read_cells_and_ports().await?;
                        measure(&anchor, &current, f64::from(self.case.outlet_pressure_pa),
                                &mut changes, &mut scales);
                        samples += 1;
                    }
                }
                let allowed = std::array::from_fn(|i| absolute[i]+policy.relative_change*scales[i]);
                let passes = |delta: [f64;4]| delta.into_iter().zip(allowed).all(|(a,b)| a<=b);
                if length == window_steps && passes(changes) {
                    consecutive.push_back(changes);
                    if consecutive.len() > policy.consecutive_windows { consecutive.pop_front(); }
                } else {
                    consecutive.clear();
                }
                windows.push_back(Window {start_step:start, end_step:self.accepted_steps(), samples,
                    complete:length == window_steps,
                    velocity_pressure_inlet_outlet_change:changes, allowed_change:allowed});
                if windows.len() > 16 { windows.pop_front(); }
                let combined = consecutive.iter().fold([0.;4], |sum, change| {
                    std::array::from_fn(|i| sum[i]+change[i])
                });
                if consecutive.len() == policy.consecutive_windows && passes(combined) {
                    status = "settled";
                    break;
                }
            }
        }
        let steady = serde_json::json!({
            "status":status, "policy":policy, "warmup_steps":warmup_steps, "window_steps":window_steps,
            "accepted_steps":self.accepted_steps(), "wall_before_export_s":elapsed(), "recent_windows":windows,
        });
        self.snapshot_with_steady_json(Some(steady)).await
    }
}
