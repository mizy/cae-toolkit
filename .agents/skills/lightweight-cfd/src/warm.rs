//! Planar solenoidal initial guesses for pressure-driven operating-point sweeps.
use crate::{
    case::mask_fingerprint, mac_faces::streamwise_faces, FlowCase, Inlet, Span, SteadyRun, NX, NY,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::{Deserialize, Serialize};
use wgpu::BufferUsages as U;

const FORMAT: &str = "lightweight-cfd-streamfunction-v1";
const W: usize = NX as usize + 1;
const H: usize = NY as usize + 1;
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialFlow {
    format: String,
    cell_size_m: f32,
    mask_fnv1a64: String,
    data_fnv1a64: String,
    streamfunction_m2_s_f32le: String,
    method: String,
    sources: Vec<Contribution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    capture: Option<Capture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prediction: Option<PredictionOrigin>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionOrigin {
    physical_case_fnv1a64: String,
    model_sha256: String,
    field_sha256: String,
    forecast_time_s: f64,
}

impl PredictionOrigin {
    fn validate(&self, case: &FlowCase) -> Result<(), String> {
        let digest = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        if self.physical_case_fnv1a64 != physical_id(case)?
            || !digest(&self.model_sha256)
            || !digest(&self.field_sha256)
            || !self.forecast_time_s.is_finite()
            || self.forecast_time_s < 0.
        {
            return Err("prediction provenance or target operating conditions do not match".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Contribution {
    case_fnv1a64: String,
    weight: f64,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    physical_case_fnv1a64: String,
    solver_revision: String,
    step: u32,
    accepted_batches_fnv1a64: String,
    report_fnv1a64: String,
    policy: serde_json::Value,
}

fn physical_id(c: &FlowCase) -> Result<String, String> {
    let mut physical = c.clone();
    physical.initial_flow = None;
    Ok(mask_fingerprint(
        serde_json::to_vec(&physical).map_err(|e| e.to_string())?,
    ))
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct InitialFlowAudit {
    pub max_divergence_per_s: f32,
    pub tolerance_per_s: f32,
    pub momentum_transport_number: f32,
}
fn supported(c: &FlowCase) -> Result<(), String> {
    if c.span != Span::Plane || c.inlet != Inlet::Pressure {
        return Err(
            "streamfunction initialization requires a span-invariant plane with pressure end faces"
                .into(),
        );
    }
    Ok(())
}
fn mask_id(mask: &[u32]) -> String {
    mask_fingerprint(mask.iter().map(|&x| x as u8))
}
impl InitialFlow {
    fn nodes(&self, case: &FlowCase, mask: &[u32]) -> Result<Vec<f32>, String> {
        supported(case)?;
        if self.method == "ai_volume_prediction" || self.prediction.is_some() {
            self.prediction
                .as_ref()
                .ok_or("missing prediction provenance")?
                .validate(case)?;
        }
        if self.format != FORMAT
            || self.cell_size_m != case.cell_size_m
            || self.mask_fnv1a64 != mask_id(mask)
        {
            return Err("initial flow does not match the target lattice and solid mask".into());
        }
        let bytes = 4 * W * H;
        if self.streamfunction_m2_s_f32le.len() != bytes.div_ceil(3) * 4 {
            return Err("wrong initial streamfunction length".into());
        }
        let raw = STANDARD
            .decode(&self.streamfunction_m2_s_f32le)
            .map_err(|e| e.to_string())?;
        if raw.len() != bytes || self.data_fnv1a64 != mask_fingerprint(raw.iter().copied()) {
            return Err("initial streamfunction fingerprint or length mismatch".into());
        }
        let values = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if !values.iter().all(|v| v.is_finite()) {
            return Err("initial streamfunction must be finite".into());
        }
        Ok(values)
    }
    pub(super) fn faces(&self, c: &FlowCase) -> Result<Vec<f32>, String> {
        let mask = c.solid_mask();
        let nodes = self.nodes(c, &mask)?;
        let h = c.cell_size_m;
        let mut faces = Vec::with_capacity(4 * mask.len());
        let mut bounds = [0f32; 2];
        for j in 0..H - 1 {
            for i in 0..W - 1 {
                let cell = i + j * (W - 1);
                let n = i + j * W;
                let left = (nodes[n + W] - nodes[n]) / h;
                let u = (nodes[n + W + 1] - nodes[n + 1]) / h;
                let v = (nodes[n + W] - nodes[n + W + 1]) / h;
                let bottom = (nodes[n] - nodes[n + 1]) / h;
                if (mask[cell] != 0 && [left, u, v, bottom].iter().any(|&x| x != 0.))
                    || (j == 0 && bottom != 0.)
                    || (j == H - 2 && v != 0.)
                {
                    return Err("initial flow penetrates a wall or solid face".into());
                }
                let div = ((u - left) + (v - bottom)).abs() / h;
                if !div.is_finite() || div > c.divergence_tolerance_per_s() {
                    return Err(format!("initial MAC divergence {div} exceeds the target projection tolerance at ({i},{j})"));
                }
                bounds[0] = bounds[0].max(u.abs()).max(left.abs());
                bounds[1] = bounds[1].max(v.abs());
                faces.extend_from_slice(&[u, v, 0., if i == 0 { left } else { 0. }]);
            }
        }
        let number = c.time_step_s / h
            * (bounds[0]
                + bounds[1]
                + c.diffusion_number_factor() * c.kinematic_viscosity_m2_s / h);
        if !number.is_finite() || number > 1. {
            return Err(format!("initial MAC transport number {number} exceeds one"));
        }
        Ok(faces)
    }
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}
fn join(parent: &mut [usize], i: usize, j: usize) {
    let a = root(parent, i);
    let b = root(parent, j);
    parent[b] = a;
}

// A constant streamfunction on each impermeable component gives exactly zero
// wall-normal flux. Treat corner-touching solid cells consistently.
fn constrain(nodes: &mut [f32], mask: &[u32]) {
    let mut parent = (0..nodes.len()).collect::<Vec<_>>();
    for i in 1..W {
        join(&mut parent, 0, i);
        join(&mut parent, (H - 1) * W, (H - 1) * W + i);
    }
    for (k, &cell) in mask.iter().enumerate() {
        if cell == 0 {
            continue;
        }
        let n = k % (W - 1) + (k / (W - 1)) * W;
        for offset in [1, W, W + 1] {
            join(&mut parent, n, n + offset);
        }
    }
    let mut sums = vec![0f64; nodes.len()];
    let mut counts = vec![0u32; nodes.len()];
    for (i, &v) in nodes.iter().enumerate() {
        let r = root(&mut parent, i);
        sums[r] += f64::from(v);
        counts[r] += 1;
    }
    for (i, v) in nodes.iter_mut().enumerate() {
        let r = root(&mut parent, i);
        *v = (sums[r] / f64::from(counts[r])) as f32;
    }
}
fn materialize(
    target: &FlowCase,
    mut nodes: Vec<f32>,
    method: &str,
    sources: Vec<Contribution>,
    capture: Option<Capture>,
    prediction: Option<PredictionOrigin>,
) -> Result<FlowCase, String> {
    let mask = target.solid_mask();
    constrain(&mut nodes, &mask);
    let data = nodes
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let mut c = target.clone();
    c.initial_flow = Some(InitialFlow {
        format: FORMAT.into(),
        cell_size_m: c.cell_size_m,
        mask_fnv1a64: mask_id(&mask),
        data_fnv1a64: mask_fingerprint(data.iter().copied()),
        streamfunction_m2_s_f32le: STANDARD.encode(data),
        method: method.into(),
        sources,
        capture,
        prediction,
    });
    c.validate()?;
    Ok(c)
}

/// @entry Bind a projected planar velocity prediction to its exact physical case.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn predicted_case_json(target: &str, packet: &str) -> Result<String, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Packet {
        format: String,
        case: FlowCase,
        streamfunction_m2_s: Vec<f32>,
        model_sha256: String,
        field_sha256: String,
        forecast_time_s: f64,
    }
    let c = FlowCase::parse(target)?;
    supported(&c)?;
    let p: Packet = serde_json::from_str(packet).map_err(|e| e.to_string())?;
    if c != p.case || c.initial_flow.is_some() || c.thermal.is_some() {
        return Err("prediction requires its matching, isothermal, unseeded target case".into());
    }
    if p.format != "lightweight-cfd-predicted-psi-v1"
        || p.streamfunction_m2_s.len() != W * H
        || !p.streamfunction_m2_s.iter().all(|v| v.is_finite())
    {
        return Err("invalid prediction format, size or nonfinite streamfunction".into());
    }
    let origin = PredictionOrigin {
        physical_case_fnv1a64: physical_id(&c)?,
        model_sha256: p.model_sha256,
        field_sha256: p.field_sha256,
        forecast_time_s: p.forecast_time_s,
    };
    let seeded = materialize(
        &c,
        p.streamfunction_m2_s,
        "ai_volume_prediction",
        vec![],
        None,
        Some(origin),
    )?;
    serde_json::to_string(&seeded).map_err(|e| e.to_string())
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
impl SteadyRun {
    /// @entry Materialize a conservative velocity seed from an accepted steady result.
    pub async fn seed_case_json(&self) -> Result<String, String> {
        if self.status() != "settled" {
            return Err("a reusable steady source must pass its stopping policy".into());
        }
        let s = &self.solver;
        supported(&s.case)?;
        let size = s.velocity.size();
        let read = s.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warm-start source velocities"),
            size,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut e = s.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&s.velocity, 0, &read, 0, size);
        s.queue.submit([e.finish()]);
        let raw = s.download_floats(&read, size).await?;
        let x = streamwise_faces(&raw, &s.case, s.display_inlet, 1);
        let mut nodes = vec![0.; W * H];
        for i in 0..W {
            let mut psi = 0.;
            for j in 0..H - 1 {
                psi += f64::from(x[i + j * W]) * f64::from(s.case.cell_size_m);
                nodes[i + (j + 1) * W] = psi as f32;
            }
        }
        let report = self.report_json()?;
        let evidence: serde_json::Value =
            serde_json::from_str(&report).map_err(|e| e.to_string())?;
        let capture = Capture {
            physical_case_fnv1a64: physical_id(&s.case)?,
            solver_revision: crate::solver_revision(),
            step: s.step,
            accepted_batches_fnv1a64: format!("{:016x}", s.accepted_batches_hash),
            report_fnv1a64: mask_fingerprint(report.bytes()),
            policy: evidence["steady"]["policy"].clone(),
        };
        let c = materialize(
            &s.case,
            nodes,
            "settled_snapshot",
            vec![],
            Some(capture),
            None,
        )?;
        serde_json::to_string(&c).map_err(|e| e.to_string())
    }
}

fn head(c: &FlowCase) -> f64 {
    f64::from(c.inlet_pressure_pa.unwrap()) - f64::from(c.outlet_pressure_pa)
}

// Gaussian radial basis cardinal weights with an affine tail. Pivot the
// small augmented system in FP64 and refuse a singular training set.
fn rbf_weights(x: &[f64], query: f64) -> Result<Vec<f64>, String> {
    let n = x.len();
    let m = n + 2;
    let width = 2. / (n - 1) as f64;
    let kernel = |a: f64, b: f64| (-0.5 * ((a - b) / width).powi(2)).exp();
    let mut a = vec![vec![0.; m + 1]; m];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = kernel(x[i], x[j]);
        }
        a[i][n] = 1.;
        a[n][i] = 1.;
        a[i][n + 1] = x[i];
        a[n + 1][i] = x[i];
        a[i][m] = kernel(x[i], query);
    }
    a[n][m] = 1.;
    a[n + 1][m] = query;
    for k in 0..m {
        let pivot = (k..m)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        if a[pivot][k].abs() < 1e-12 {
            return Err("ill-conditioned RBF pressure samples".into());
        }
        a.swap(k, pivot);
        let scale = a[k][k];
        for v in &mut a[k][k..] {
            *v /= scale;
        }
        let (prior, rest) = a.split_at_mut(k);
        let (row, following) = rest.split_first_mut().unwrap();
        for other in prior.iter_mut().chain(following) {
            let factor = other[k];
            for j in k..=m {
                other[j] -= factor * row[j];
            }
        }
    }
    Ok(a[..n].iter().map(|r| r[m]).collect())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Sources {
    Bank(Vec<FlowCase>),
    Single(Box<FlowCase>),
}

/// @entry Prepare a portable, validated initial field for a target physical case.
/// Linear and RBF methods interpolate within a fixed-geometry pressure sweep.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn warm_case_json(target: &str, sources: &str, method: &str) -> Result<String, String> {
    let target = FlowCase::parse(target)?;
    supported(&target)?;
    let mut samples = match serde_json::from_str::<Sources>(sources).map_err(|e| e.to_string())? {
        Sources::Bank(v) => v,
        Sources::Single(v) => vec![*v],
    };
    if samples.is_empty() {
        return Err("provide at least one source case with a velocity seed".into());
    }
    let interpolate = matches!(method, "linear" | "cubic" | "rbf");
    let mask = target.solid_mask();
    for c in &samples {
        c.validate()?;
        supported(c)?;
        if c.cell_size_m != target.cell_size_m {
            return Err("warm-start source and target require the same physical lattice".into());
        }
        let capture=c.initial_flow.as_ref().and_then(|seed|seed.capture.as_ref())
            .ok_or("source must be captured from a settled run; a predicted seed alone is not a training sample")?;
        if capture.physical_case_fnv1a64 != physical_id(c)? {
            return Err(
                "source operating conditions differ from its recorded steady capture".into(),
            );
        }
        if interpolate
            && (c.solid_mask() != mask
                || c.wall != target.wall
                || c.thermal.is_some()
                || target.thermal.is_some()
                || c.kinematic_viscosity_m2_s != target.kinematic_viscosity_m2_s
                || c.density_kg_m3 != target.density_kg_m3)
        {
            return Err("pressure interpolation requires the same obstacle mask, walls and isothermal fluid".into());
        }
    }
    samples.sort_by(|a, b| head(a).total_cmp(&head(b)));
    let q = head(&target);
    let nearest = samples
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let mismatches = if interpolate {
                0
            } else {
                c.solid_mask()
                    .iter()
                    .zip(&mask)
                    .filter(|(a, b)| a != b)
                    .count()
            };
            (mismatches, (head(c) - q).abs(), index)
        })
        .min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
        .unwrap()
        .2;
    let mut weights = vec![0.; samples.len()];
    match method {
        "reuse" => weights[nearest] = 1.,
        "scaled" => {
            let source = &samples[nearest];
            if head(source) == 0. {
                return Err("cannot scale a zero pressure difference".into());
            }
            weights[nearest] = q / head(source)
                * f64::from(source.density_kg_m3)
                * f64::from(source.kinematic_viscosity_m2_s)
                / (f64::from(target.density_kg_m3) * f64::from(target.kinematic_viscosity_m2_s));
        }
        "linear" | "cubic" | "rbf" => {
            let x: Vec<_> = samples.iter().map(head).collect();
            if x.len() < 2 || x.windows(2).any(|p| p[0] == p[1]) || q < x[0] || q > x[x.len() - 1] {
                return Err("interpolation requires distinct pressure samples bracketing the requested pressure difference".into());
            }
            if method == "linear" {
                let i = x.partition_point(|&v| v < q).clamp(1, x.len() - 1);
                let t = (q - x[i - 1]) / (x[i] - x[i - 1]);
                weights[i - 1] = 1. - t;
                weights[i] = t;
            } else if method == "cubic" {
                if x.len() < 4 {
                    return Err(
                        "cubic interpolation requires at least four pressure samples".into(),
                    );
                }
                let start = x
                    .partition_point(|&v| v < q)
                    .saturating_sub(2)
                    .min(x.len() - 4);
                for i in start..start + 4 {
                    weights[i] = (start..start + 4)
                        .filter(|&j| j != i)
                        .map(|j| (q - x[j]) / (x[i] - x[j]))
                        .product();
                }
            } else {
                // An operating-point bank is small. Bound the dense fit before allocating it.
                if x.len() > 64 {
                    return Err("RBF fit supports at most 64 pressure centres".into());
                }
                let norm = |v: f64| (v - x[0]) / (x[x.len() - 1] - x[0]);
                weights = rbf_weights(&x.iter().copied().map(norm).collect::<Vec<_>>(), norm(q))?;
            }
        }
        _ => return Err("warm-start method must be reuse, scaled, linear, cubic or rbf".into()),
    }
    let mut nodes = vec![0f64; W * H];
    let mut ids = Vec::new();
    for (idx, (c, w)) in samples.iter().zip(weights).enumerate() {
        if w == 0. && !(method == "scaled" && idx == nearest) {
            continue;
        }
        let seed = c.initial_flow.as_ref().unwrap();
        let values = seed.nodes(c, &c.solid_mask())?;
        for (a, b) in nodes.iter_mut().zip(values) {
            *a += w * f64::from(b);
        }
        ids.push(Contribution {
            case_fnv1a64: mask_fingerprint(serde_json::to_vec(c).map_err(|e| e.to_string())?),
            weight: w,
        });
    }
    let c = materialize(
        &target,
        nodes.into_iter().map(|v| v as f32).collect(),
        method,
        ids,
        None,
        None,
    )?;
    serde_json::to_string(&c).map_err(|e| e.to_string())
}
