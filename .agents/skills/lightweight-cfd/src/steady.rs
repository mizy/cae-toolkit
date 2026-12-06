//! Fixed-condition settling checks with per-step, whole-field window envelopes.
use crate::{
    replay::Batch, FlowCase, Inlet, Pressure, Solver, FRAME_FLOATS, FRAME_LIFT, SLICE_BYTES,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use wgpu::BufferUsages as U;

const CHANNELS: usize = 8;
const BYTES: u64 = (2 * CHANNELS * 4) as u64;
const HISTORY: usize = 64;

pub(super) struct Probe {
    anchor: wgpu::Buffer,
    peaks: wgpu::Buffer,
    backup: wgpu::Buffer,
    read: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    groups: u32,
}
impl Probe {
    async fn new(s: &Solver) -> Result<Self, String> {
        let make = |name, size, usage| {
            s.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let state = s.thermal.as_ref().map(|t| &t.current);
        let scalar_offset = s.velocity.size() + s.pressure.size() + state.map_or(0, |b| b.size());
        let anchor = make(
            "steady window start",
            scalar_offset + 48,
            U::STORAGE | U::COPY_DST,
        );
        let cells = s.velocity.size() / 16;
        let bytes = BYTES + if state.is_some() { (cells / 64) * 8 } else { 0 };
        let peaks = make(
            "steady window maxima",
            bytes,
            U::STORAGE | U::COPY_SRC | U::COPY_DST,
        );
        let backup = make("steady window rollback", bytes, U::COPY_SRC | U::COPY_DST);
        let read = make("steady window readback", bytes, U::COPY_DST | U::MAP_READ);
        let shader=format!("const GRID_X:u32={nx}u;const PLANE_CELLS:u32={plane}u;const CELLS:u32={cells}u;const SCALAR_OFFSET:u32={}u;const MASK_VECS:u32={}u;
            const VOLUME:bool={};const THERMAL:bool={};const DROP:f32={:e};const RHO:f32={:e};const SPAN:f32={:e};\n{}",
            scalar_offset/4,s.mask_buffer.size()/16,s.case.is_volumetric(),state.is_some(),s.case.kinematic_drive_drop(),
            s.case.density_kg_m3,s.case.domain_size_m()[2],include_str!("steady.wgsl"),nx=crate::NX,plane=crate::NX*crate::NY);
        let validation = s.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = s.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("steady field checks"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = s
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("steady window envelope"),
                layout: None,
                module: &module,
                entry_point: Some("observe"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(err) = validation.pop().await {
            return Err(err.to_string());
        }
        let validation = s.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffers = [
            &s.velocity,
            &s.pressure,
            state.unwrap_or(&s.pressure),
            &anchor,
            &s.pixels,
            &peaks,
            &s.mask_buffer,
        ];
        let entries = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind = s.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if let Some(err) = validation.pop().await {
            return Err(err.to_string());
        }
        Ok(Self {
            anchor,
            peaks,
            backup,
            read,
            pipeline,
            bind,
            groups: (cells / 64) as u32,
        })
    }
    fn begin(&self, s: &Solver) {
        let mut e = s.device.create_command_encoder(&Default::default());
        let mut offset = 0;
        for b in [&s.velocity, &s.pressure]
            .into_iter()
            .chain(s.thermal.as_ref().map(|t| &t.current))
        {
            e.copy_buffer_to_buffer(b, 0, &self.anchor, offset, b.size());
            offset += b.size();
        }
        e.copy_buffer_to_buffer(&s.pixels, SLICE_BYTES, &self.anchor, offset, 48);
        e.clear_buffer(&self.peaks, 0, None);
        s.queue.submit([e.finish()]);
    }
    pub(super) fn observe(&self, e: &mut wgpu::CommandEncoder) {
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }
    pub(super) fn checkpoint(&self, e: &mut wgpu::CommandEncoder, restore: bool) {
        let (from, to) = if restore {
            (&self.backup, &self.peaks)
        } else {
            (&self.peaks, &self.backup)
        };
        e.copy_buffer_to_buffer(from, 0, to, 0, self.peaks.size());
    }
    async fn maxima(&self, s: &Solver) -> Result<Vec<f32>, String> {
        let mut e = s.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.peaks, 0, &self.read, 0, self.peaks.size());
        s.queue.submit([e.finish()]);
        let values = s.download_floats(&self.read, self.peaks.size()).await?;
        if !values.iter().all(|x| x.is_finite()) {
            return Err("nonfinite steady observation".into());
        }
        Ok(values)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Policy {
    window_s: f64,
    max_steps: u32,
    consecutive_windows: u32,
    relative_change: f64,
    rate_fraction: f64,
    velocity_absolute_m_s: f64,
    pressure_absolute_pa: f64,
    thermal_state_absolute_k: f64,
    drag_absolute_n: f64,
    flow_absolute_m3_s: f64,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            window_s: 0.5,
            max_steps: 4000 * crate::GRID_FACTOR,
            consecutive_windows: 3,
            relative_change: 0.005,
            rate_fraction: 0.02,
            velocity_absolute_m_s: 1e-5,
            pressure_absolute_pa: 1e-5,
            thermal_state_absolute_k: 0.01,
            drag_absolute_n: 1e-6,
            flow_absolute_m3_s: 1e-7,
        }
    }
}
impl Policy {
    fn window_steps(&self, dt: f32) -> Result<u32, String> {
        let n = self.window_s / f64::from(dt);
        if !n.is_finite()
            || n <= 0.
            || n.ceil() > u32::MAX as f64
            || self.max_steps == 0
            || self.consecutive_windows == 0
        {
            return Err("provide a positive representable window, step budget and number of confirmation windows".into());
        }
        if !(self.relative_change.is_finite()
            && self.relative_change >= 0.
            && self.relative_change <= 1.
            && self.rate_fraction >= 0.
            && self.rate_fraction <= 1.
            && self.absolute().iter().all(|v| v.is_finite() && *v >= 0.))
        {
            return Err("relative limits must lie in [0,1] and absolute tolerances must be finite and nonnegative".into());
        }
        // Match decimal multiples of an FP32 dt to the intended integral step.
        let nearest = n.round();
        Ok(
            if nearest >= 1. && (nearest - n).abs() <= n * f64::from(f32::EPSILON) {
                nearest as u32
            } else {
                n.ceil() as u32
            },
        )
    }
    fn absolute(&self) -> [f64; CHANNELS] {
        [
            self.velocity_absolute_m_s,
            self.pressure_absolute_pa,
            self.thermal_state_absolute_k,
            self.drag_absolute_n,
            self.pressure_absolute_pa,
            self.flow_absolute_m3_s,
            self.flow_absolute_m3_s,
            self.drag_absolute_n,
        ]
    }
}

#[derive(Serialize)]
struct Check {
    quantity: &'static str,
    unit: &'static str,
    max_departure: f64,
    scale: f64,
    allowed: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    decay_allowed: Option<f64>,
    passed: bool,
}
#[derive(Serialize)]
struct Trend {
    quantity: &'static str,
    unit: &'static str,
    state: &'static str,
    estimated_remaining: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    five_window_bound: Option<f64>,
    allowed: f64,
    passed: bool,
}

// A single exponentially decaying mode gives remaining drift |b|²/(|a|-|b|)
// from successive signed changes a and b across equal physical intervals.
fn trend(
    quantity: &'static str,
    unit: &'static str,
    x: [f64; 5],
    absolute: f64,
    relative: f64,
) -> Trend {
    let scale = x.iter().map(|v| v.abs()).fold(0., f64::max);
    let allowed = absolute + relative * scale;
    let roundoff = 8. * f64::from(f32::EPSILON) * scale;
    let a = x[2] - x[0];
    let b = x[4] - x[2];
    let (state, estimated_remaining, passed) = if b.abs() <= roundoff {
        ("flat", None, true)
    } else if a * b <= 0. || x.windows(2).any(|p| (p[1] - p[0]) * b.signum() < -roundoff) {
        ("nonmonotonic", None, true)
    } else if b.abs() >= a.abs() {
        ("persistent_drift", None, false)
    } else {
        let tail = b.abs() * (b.abs() / (a.abs() - b.abs()));
        ("decaying", Some(tail), tail <= allowed)
    };
    Trend {
        quantity,
        unit,
        state,
        estimated_remaining,
        five_window_bound: None,
        allowed,
        passed,
    }
}

// By the triangle inequality, the sum of window departures bounds the
// drift of any component from the first anchor throughout these five windows.
// For coherently shrinking envelopes, also test a single-mode tail estimate.
fn field_trend(
    name: &'static str,
    unit: &'static str,
    d: [f64; 5],
    scale: f64,
    allowed: f64,
) -> Trend {
    let bound = d.iter().sum::<f64>();
    let noise = 16. * f64::from(f32::EPSILON) * scale;
    let mut tail = None;
    if d[4] > noise && d.windows(2).all(|p| p[1] <= p[0] + noise) && d[4] < d[2] && d[2] < d[0] {
        let ratio = (d[4] / d[2]).sqrt().max((d[2] / d[0]).sqrt());
        if ratio < 1. {
            tail = Some(d[4] * ratio / (1. - ratio));
        }
    }
    Trend {
        quantity: name,
        unit,
        state: if tail.is_some() {
            "envelope_decay"
        } else {
            "envelope_only"
        },
        estimated_remaining: tail,
        five_window_bound: Some(bound),
        allowed,
        passed: bound <= allowed && tail.is_none_or(|v| v <= allowed),
    }
}

struct Endpoint {
    observables: [f64; CHANNELS],
    field_changes: [f64; 2],
}

#[derive(Serialize)]
struct Window {
    start_step: u32,
    end_step: u32,
    complete: bool,
    after_ramp: bool,
    passed: bool,
    passing_streak: u32,
    outlet_flow_m3_s: f64,
    section_pressure_drop_pa: f64,
    checks: Vec<Check>,
    trend_ready: bool,
    trends: Vec<Trend>,
}

struct Gate {
    policy: Policy,
    steps: u32,
    start: u32,
    count: u32,
    streak: u32,
    peak: [f64; CHANNELS],
    history: VecDeque<Window>,
    endpoints: VecDeque<Endpoint>,
}
impl Gate {
    fn finish(
        &mut self,
        end: u32,
        ramp: u32,
        thermal: bool,
        values: &[f32],
        endpoints: [f64; CHANNELS],
    ) {
        let names = [
            "face_velocity",
            "fluid_pressure",
            "thermal_state_over_cp",
            "body_drag",
            "section_pressure_drop",
            "inlet_flow",
            "outlet_flow",
            "body_lift",
        ];
        let units = ["m/s", "Pa", "K", "N", "Pa", "m3/s", "m3/s", "N"];
        let complete = end - self.start == self.steps;
        let after_ramp = self.start >= ramp;
        let mut checks = Vec::new();
        for (i, abs_floor) in self.policy.absolute().into_iter().enumerate() {
            if i == 2 && !thermal {
                continue;
            }
            let change = f64::from(values[i]);
            let scale = f64::from(values[CHANNELS + i]);
            let allowed = abs_floor + self.policy.relative_change * scale;
            if complete {
                self.peak[i] = self.peak[i].max(change);
            }
            // Prevent apparent convergence solely because a short physical window
            // captures a tiny part of a slow start-up. A roundoff allowance applies
            // to this decay test only. The physical departure limit still applies.
            let decay_allowed = (i == 0 || i == 2).then(|| {
                self.peak[i] * self.policy.rate_fraction + 16. * f64::from(f32::EPSILON) * scale
            });
            checks.push(Check {
                quantity: names[i],
                unit: units[i],
                max_departure: change,
                scale,
                allowed,
                decay_allowed,
                passed: change <= allowed && decay_allowed.is_none_or(|limit| change <= limit),
            });
        }
        if complete && after_ramp {
            if self.endpoints.len() == 5 {
                self.endpoints.pop_front();
            }
            self.endpoints.push_back(Endpoint {
                observables: endpoints,
                field_changes: [f64::from(values[0]), f64::from(values[2])],
            });
        }
        let trend_ready = complete && after_ramp && self.endpoints.len() == 5;
        let mut trends = Vec::new();
        if trend_ready {
            // The thermal state extrema use specific enthalpy/cp for PCM.
            for (j, field) in [0, 2].into_iter().enumerate() {
                if field == 2 && !thermal {
                    continue;
                }
                let d = std::array::from_fn(|k| self.endpoints[k].field_changes[j]);
                let scale = f64::from(values[CHANNELS + field]);
                trends.push(field_trend(
                    if field == 0 {
                        "velocity_envelope"
                    } else {
                        "thermal_envelope"
                    },
                    units[field],
                    d,
                    scale,
                    self.policy.absolute()[field] + self.policy.relative_change * scale,
                ));
            }
            let ids = [
                "max_speed",
                "body_drag",
                "section_pressure_drop",
                "inlet_flow",
                "outlet_flow",
                "thermal_state_max",
                "thermal_state_min",
                "body_lift",
            ];
            let units = ["m/s", "N", "Pa", "m3/s", "m3/s", "K", "K", "N"];
            let abs = self.policy.absolute();
            for (i, absolute) in [
                abs[0], abs[3], abs[4], abs[5], abs[6], abs[2], abs[2], abs[7],
            ]
            .into_iter()
            .enumerate()
            {
                if (5..=6).contains(&i) && !thermal {
                    continue;
                }
                let x = std::array::from_fn(|j| self.endpoints[j].observables[i]);
                trends.push(trend(
                    ids[i],
                    units[i],
                    x,
                    absolute,
                    self.policy.relative_change,
                ));
            }
        }
        let passed = complete
            && after_ramp
            && trend_ready
            && checks.iter().all(|c| c.passed)
            && trends.iter().all(|c| c.passed);
        if complete {
            self.streak = if passed { self.streak + 1 } else { 0 };
        }
        self.count += 1;
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(Window {
            start_step: self.start,
            end_step: end,
            complete,
            after_ramp,
            passed,
            passing_streak: self.streak,
            outlet_flow_m3_s: endpoints[4],
            section_pressure_drop_pa: endpoints[2],
            checks,
            trend_ready,
            trends,
        });
        self.start = end;
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub struct SteadyRun {
    pub(crate) solver: Solver,
    gate: Gate,
    batches: Vec<Batch>,
    status: &'static str,
    error: Option<String>,
    last_drag: f32,
    last_lift: f32,
    peak_divergence: f32,
}
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
impl SteadyRun {
    /// @entry Create a monitored run from rest under fixed physical boundary conditions.
    pub async fn from_json(case: &str, settings: &str) -> Result<SteadyRun, String> {
        #[derive(Deserialize)]
        struct Header {
            format: Option<String>,
            steady: Option<Saved>,
        }
        #[derive(Deserialize)]
        struct Saved {
            policy: Policy,
        }
        let xml = case.trim_start().starts_with('<');
        let header: Option<Header> = if xml {
            None
        } else {
            Some(serde_json::from_str(case).map_err(|e| e.to_string())?)
        };
        let case = if xml || header.as_ref().is_some_and(|h| h.format.is_some()) {
            let plan = crate::ReplayPlan::parse(case)?;
            if !plan.changes().is_empty() {
                return Err(
                    "steady runs require fixed controls; supply a fixed physical case".into(),
                );
            }
            plan.case().clone()
        } else {
            FlowCase::parse(case)?
        };
        let policy: Policy = if settings.trim().is_empty() {
            header
                .and_then(|h| h.steady)
                .map(|saved| saved.policy)
                .unwrap_or_default()
        } else {
            serde_json::from_str(settings).map_err(|e| e.to_string())?
        };
        let steps = policy.window_steps(case.time_step_s)?;
        let mut solver = Solver::from_case(&case).await?;
        // Establish the physical start-of-window force and pressure drop even
        // at step zero, where a pressure-driven case already has a linear lift.
        solver.select_slice(4)?;
        let mut initial = solver.device.create_command_encoder(&Default::default());
        {
            let mut pass = initial.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &solver.bind, &[]);
            solver.dispatch(&mut pass, crate::Kernel::Summarize);
        }
        solver.queue.submit([initial.finish()]);
        let probe = Probe::new(&solver).await?;
        probe.begin(&solver);
        solver.steady = Some(probe);
        Ok(Self {
            solver,
            gate: Gate {
                policy,
                steps,
                start: 0,
                count: 0,
                streak: 0,
                peak: [0.; CHANNELS],
                history: VecDeque::new(),
                endpoints: VecDeque::new(),
            },
            batches: vec![],
            status: "running",
            error: None,
            last_drag: 0.,
            last_lift: 0.,
            peak_divergence: 0.,
        })
    }
    /// @entry Inspect the last accepted field of the monitored fixed-condition run.
    pub async fn volume_frame(&self) -> Result<Vec<f32>, String> {
        self.solver.volume_frame().await
    }
    pub fn status(&self) -> String {
        self.status.into()
    }
    pub fn accepted_steps(&self) -> u32 {
        self.solver.step
    }
    pub fn windows_checked(&self) -> u32 {
        self.gate.count
    }
    pub fn cancel(&mut self) {
        if self.status == "running" {
            self.status = "cancelled";
        }
    }
    pub fn last_window_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.gate.history.back()).map_err(|e| e.to_string())
    }
    pub async fn advance(&mut self) -> Result<(), String> {
        if self.status != "running" {
            return Ok(());
        }
        if let Err(e) = self.advance_monitored().await {
            self.status = "failed";
            self.error = Some(e.clone());
            return Err(e);
        }
        Ok(())
    }
    pub fn report_json(&self) -> Result<String, String> {
        let s = &self.solver;
        let span = f64::from(s.case.domain_size_m()[2]);
        let f = s.flow_metrics();
        let thermal = s.thermal_metrics();
        let final_flow = (s.step > 0).then(|| {
            serde_json::json!({
                "drag_n": f64::from(self.last_drag)*span,
                "lift_n": f64::from(self.last_lift)*span,
                "section_pressure_drop_pa": f[0],
                "inlet_flow_m3_s": f64::from(f[1])*span,
                "outlet_flow_m3_s": f64::from(f[2])*span
            })
        });
        let path = s.pressure_path_for(
            s.case.pressure != Pressure::Baseline,
            s.case.inlet_speed_m_s,
        );
        let paths = if s.step > 0 {
            vec![serde_json::json!({"step":1,"path":path})]
        } else {
            vec![]
        };
        let assessment = serde_json::json!({
            "format": "lightweight-cfd-settling-v1",
            "status": self.status,
            "error": self.error,
            "policy": self.gate.policy,
            "initial_flow_audit": s.initial_flow_audit(),
            "initial_condition": if s.case.initial_flow.is_some(){"streamfunction_seed"}else if s.case.wake_pulse.is_some(){"wake_pulse"}else{"rest"},
            "window_steps": self.gate.steps,
            "effective_window_s": f64::from(self.gate.steps)*f64::from(s.case.time_step_s),
            "windows_checked": self.gate.count,
            "omitted_windows": self.gate.count as usize-self.gate.history.len(),
            "passing_streak": self.gate.streak,
            "windows": self.gate.history,
            "time_s": f64::from(s.step)*f64::from(s.case.time_step_s),
            "peak_divergence_s_inv": self.peak_divergence,
            "divergence_tolerance_s_inv": s.divergence_tolerance_per_s(),
            "final_flow": final_flow,
            "temperature_max_k": (s.step>0).then(||thermal.get(1).copied()).flatten(),
            "material_liquid_fraction": (s.step>0).then(||thermal.get(10).copied()).flatten()
        });
        serde_json::to_string(&serde_json::json!({
            "format": crate::REPLAY_FORMAT,
            "solver_revision": crate::solver_revision(),
            "case": s.case,
            "steps": s.step,
            "changes": [],
            "batches": self.batches,
            "accepted_batches_fnv1a64": format!("{:016x}",s.accepted_batches_hash),
            "pressure_paths": paths,
            "device": s.device_description(),
            "steady": assessment
        }))
        .map_err(|e| e.to_string())
    }
}
impl SteadyRun {
    async fn advance_monitored(&mut self) -> Result<(), String> {
        let s = &mut self.solver;
        let budget = self.gate.policy.max_steps;
        let count = (budget - s.step)
            .min(self.gate.steps - (s.step - self.gate.start))
            .min(16);
        let frames = s
            .advance_batch(
                s.case.inlet_speed_m_s,
                4,
                s.case.pressure != Pressure::Baseline,
                count,
            )
            .await?;
        Batch::append(&mut self.batches, count);
        for f in frames.chunks_exact(FRAME_FLOATS) {
            self.peak_divergence = self.peak_divergence.max(f[4]);
            self.last_drag = f[0];
            self.last_lift = f[FRAME_LIFT];
        }
        if s.step - self.gate.start == self.gate.steps || s.step == budget {
            let probe = s.steady.as_ref().unwrap();
            let values = probe.maxima(s).await?;
            let ramp = if s.case.inlet != Inlet::Pressure && s.case.inlet_speed_m_s != 0. {
                60 * crate::GRID_FACTOR
            } else {
                0
            };
            let span = f64::from(s.case.domain_size_m()[2]);
            let flow = s.flow_metrics();
            let mut end = [
                f64::from(frames[frames.len() - FRAME_FLOATS + 3]),
                f64::from(self.last_drag) * span,
                f64::from(flow[0]),
                f64::from(flow[1]) * span,
                f64::from(flow[2]) * span,
                0.,
                0.,
                f64::from(self.last_lift) * span,
            ];
            if s.thermal.is_some() {
                let groups = &values[2 * CHANNELS..];
                end[5] = f64::from(
                    groups
                        .chunks_exact(2)
                        .map(|v| v[0])
                        .fold(f32::NEG_INFINITY, f32::max),
                );
                end[6] = f64::from(
                    groups
                        .chunks_exact(2)
                        .map(|v| v[1])
                        .fold(f32::INFINITY, f32::min),
                );
            }
            self.gate
                .finish(s.step, ramp, s.thermal.is_some(), &values, end);
            if self.gate.streak >= self.gate.policy.consecutive_windows {
                self.status = "settled";
            } else if s.step == budget {
                self.status = "budget_exhausted";
            } else {
                probe.begin(s);
            }
        }
        Ok(())
    }
}

impl Drop for SteadyRun {
    fn drop(&mut self) {
        self.solver.device.destroy();
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn exponential_tail_and_constant_drift_are_distinct() {
        let t = trend("Q", "m3/s", [0., 0.5, 0.75, 0.875, 0.9375], 0.05, 0.);
        assert_eq!(t.state, "decaying");
        assert!((t.estimated_remaining.unwrap() - 0.0625).abs() < 1e-12);
        assert!(!t.passed);
        let d = trend("Q", "m3/s", [-1., -2., -3., -4., -5.], 10., 0.01);
        assert_eq!(d.state, "persistent_drift");
        assert!(!d.passed);
    }
    #[test]
    fn intermediate_motion_and_speculative_rollback_are_visible_to_the_window() {
        pollster::block_on(async {
            let s = Solver::new().await.unwrap();
            let probe = Probe::new(&s).await.unwrap();
            probe.begin(&s);
            // A single physical MAC face moves and comes back before the window ends.
            let move_face = |v: f32| {
                s.queue
                    .write_buffer(&s.velocity, 160, bytemuck::bytes_of(&v));
                let mut e = s.device.create_command_encoder(&Default::default());
                probe.observe(&mut e);
                s.queue.submit([e.finish()]);
            };
            move_face(0.125);
            move_face(0.);
            let accepted = probe.maxima(&s).await.unwrap();
            assert_eq!(accepted[0], 0.125);
            let mut e = s.device.create_command_encoder(&Default::default());
            probe.checkpoint(&mut e, false);
            s.queue.submit([e.finish()]);
            move_face(3.);
            assert_eq!(probe.maxima(&s).await.unwrap()[0], 3.);
            let mut e = s.device.create_command_encoder(&Default::default());
            probe.checkpoint(&mut e, true);
            s.queue.submit([e.finish()]);
            assert_eq!(probe.maxima(&s).await.unwrap(), accepted);
        });
    }
}
