//! Two-dimensional cases on the shared cut-face MAC solver.
use crate::case::{cross, edges, overlap, signed_area, validate_simple_polygon, Point};
use crate::local_mesh::{LocalMesh, EXTERIOR};
use crate::stl::{oriented_cut_surface, CutSurface};
use crate::{LocalMac, LocalMacCase, LocalMacPlan, LocalMomentumScheme, TunnelWall, WindTunnel};
use serde::{Deserialize, Serialize};

const MAX_CELLS: usize = 131_072;

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Physics {
    PlanarMac,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarGeometry {
    bounds_m: [[f32; 2]; 2],
    #[serde(default)]
    solids: Vec<Vec<[f32; 2]>>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum PlanarGrid {
    Uniform { cells: [usize; 2] },
    Graded { cell_edges_m: [Vec<f32>; 2] },
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarBoundaries {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inlet_speed_m_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inlet_pressure_pa: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inlet_profile: Option<InletProfile>,
    #[serde(default)]
    inlet_ramp_steps: u32,
    outlet_pressure_pa: f32,
    bottom: TunnelWall,
    top: TunnelWall,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum InletProfile {
    Parabolic,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarFluid {
    density_kg_m3: f32,
    kinematic_viscosity_m2_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sound_speed_m_s: Option<f32>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarCase {
    physics: Physics,
    geometry: PlanarGeometry,
    grid: PlanarGrid,
    boundary_conditions: PlanarBoundaries,
    fluid: PlanarFluid,
    time_step_s: f32,
    max_fractional_volume_imbalance_per_step: f32,
    #[serde(default = "default_momentum_scheme")]
    momentum_scheme: LocalMomentumScheme,
}

fn default_momentum_scheme() -> LocalMomentumScheme {
    LocalMomentumScheme::LinearUpwind
}

fn xy(p: [f32; 3]) -> [f32; 2] {
    [p[0], p[1]]
}

impl PlanarCase {
    fn make_grid(&self) -> Result<[Vec<f32>; 2], String> {
        let [lo, hi] = self.geometry.bounds_m;
        if (0..2).any(|d| !lo[d].is_finite() || !hi[d].is_finite() || hi[d] <= lo[d]) {
            return Err("planar bounds_m must have finite, increasing corners".into());
        }
        let cells = match &self.grid {
            PlanarGrid::Uniform { cells } => *cells,
            PlanarGrid::Graded { cell_edges_m } => {
                cell_edges_m.each_ref().map(|e| e.len().saturating_sub(1))
            }
        };
        if cells.into_iter().any(|n| n < 2)
            || !cells[0]
                .checked_mul(cells[1])
                .is_some_and(|n| n <= MAX_CELLS)
        {
            return Err(format!(
                "planar grid needs at least two cells per axis and at most {MAX_CELLS} total"
            ));
        }
        let grid = match &self.grid {
            PlanarGrid::Uniform { .. } => std::array::from_fn(|axis| {
                let n = cells[axis];
                let a = f64::from(lo[axis]);
                let b = f64::from(hi[axis]);
                (0..=n)
                    .map(|i| (a + (b - a) * i as f64 / n as f64) as f32)
                    .collect()
            }),
            PlanarGrid::Graded { cell_edges_m } => cell_edges_m.clone(),
        };
        for (axis, e) in grid.iter().enumerate() {
            if e.first() != Some(&lo[axis]) || e.last() != Some(&hi[axis]) {
                return Err(
                    "planar edge arrays must start and end at the declared bounds_m".into(),
                );
            }
        }
        Ok(grid)
    }

    fn kernel_case(&self) -> Result<LocalMacCase, String> {
        let [x, y] = self.make_grid()?;
        let bc = &self.boundary_conditions;
        if bc.inlet_speed_m_s.is_some() == bc.inlet_pressure_pa.is_some() {
            return Err("provide exactly one of inlet_speed_m_s or inlet_pressure_pa".into());
        }
        if bc.inlet_profile.is_some() && bc.inlet_speed_m_s.is_none() {
            return Err("inlet_profile requires a prescribed mean inlet_speed_m_s".into());
        }
        Ok(LocalMacCase {
            max_cells: (x.len() - 1) * (y.len() - 1),
            narrow_wake_refinement: false,
            cell_edges_m: [x, y, vec![0., 1.]],
            wind_tunnel: WindTunnel {
                floor: bc.bottom,
                ceiling: bc.top,
                sides: TunnelWall::Slip,
            },
            inlet_speed_m_s: bc.inlet_speed_m_s.unwrap_or(0.),
            inlet_pressure_pa: bc.inlet_pressure_pa,
            outlet_pressure_pa: bc.outlet_pressure_pa,
            density_kg_m3: self.fluid.density_kg_m3,
            sound_speed_m_s: self.fluid.sound_speed_m_s,
            kinematic_viscosity_m2_s: self.fluid.kinematic_viscosity_m2_s,
            time_step_s: self.time_step_s,
            adaptive_time_step: None,
            max_fractional_volume_imbalance_per_step: self.max_fractional_volume_imbalance_per_step,
            inlet_ramp_steps: bc.inlet_ramp_steps,
            dual_momentum: true,
            momentum_scheme: Some(self.momentum_scheme),
            dual_reconstruction: false,
            dual_centroid_reconstruction: false,
            sealed_wall_transfer: false,
            cut_transport_correction: false,
            wale_coefficient: None,
            smagorinsky_coefficient: None,
            volume_weighted_face_momentum: false,
            scale_to_m: 1.,
        })
    }
}

fn interior(point: Point, ring: &[Point]) -> bool {
    edges(ring).fold(false, |inside, (a, b)| {
        if (a[1] > point[1]) != (b[1] > point[1])
            && point[0] < a[0] + (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1])
        {
            !inside
        } else {
            inside
        }
    })
}

fn cap_triangles(points: &[Point]) -> Result<Vec<[usize; 3]>, String> {
    let mut ring: Vec<_> = (0..points.len()).collect();
    let mut tris = Vec::new();
    while ring.len() > 3 {
        let ear = (0..ring.len())
            .find_map(|i| {
                let n = ring.len();
                let indices = [ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]];
                let [a, b, c] = indices.map(|i| points[i]);
                (cross(a, b, c) > 0.
                    && !ring.iter().any(|j| {
                        if indices.contains(j) {
                            return false;
                        }
                        let p = points[*j];
                        cross(a, b, p) >= 0. && cross(b, c, p) >= 0. && cross(c, a, p) >= 0.
                    }))
                .then_some((i, indices))
            })
            .ok_or("cannot triangulate the planar solid boundary")?;
        ring.remove(ear.0);
        tris.push(ear.1);
    }
    tris.push([ring[0], ring[1], ring[2]]);
    Ok(tris)
}

fn triangle_record(stl: &mut Vec<u8>, vertices: [[f32; 3]; 3]) {
    stl.extend([0_u8; 12]);
    for value in vertices.into_iter().flatten() {
        stl.extend(value.to_le_bytes());
    }
    stl.extend([0_u8; 2]);
}

impl PlanarGeometry {
    // Integrate the 2-D area and apertures with the existing cut geometry
    // integrator at unit depth. The caps only close each mathematical prism.
    // There are no z velocity faces or viscous cap walls in the graph.
    fn cut_surface(&self) -> Result<(Vec<u8>, CutSurface), String> {
        let [lo, hi] = self.bounds_m.map(|p| p.map(f64::from));
        let mut rings: Vec<Vec<Point>> = Vec::new();
        for (i, ring) in self.solids.iter().enumerate() {
            let mut points: Vec<_> = ring.iter().map(|p| p.map(f64::from)).collect();
            validate_simple_polygon(&points).map_err(|e| format!("planar solid {i}: {e}"))?;
            if points
                .iter()
                .any(|p| (0..2).any(|d| p[d] < lo[d] || p[d] > hi[d]))
            {
                return Err(format!("planar solid {i} lies outside bounds_m"));
            }
            for (j, other) in rings.iter().enumerate() {
                if interior(points[0], other)
                    || interior(other[0], &points)
                    || edges(&points).any(|(a, b)| edges(other).any(|(c, d)| overlap(a, b, c, d)))
                {
                    return Err(format!("planar solids {j} and {i} overlap or touch; provide their union as one polygon"));
                }
            }
            if signed_area(&points) < 0. {
                points.reverse();
            }
            rings.push(points);
        }
        if rings.is_empty() {
            let corner = [lo[0], lo[1], 0.];
            return Ok((
                Vec::new(),
                CutSurface {
                    facets: Vec::new(),
                    neighbors: Vec::new(),
                    bounds_m: [corner; 2],
                    volume_m3: 0.,
                    shell_count: 0,
                },
            ));
        }
        let mut bytes = vec![0; 84];
        for ring in &rings {
            let vertex = |i: usize, z: f32| [ring[i][0] as f32, ring[i][1] as f32, z];
            for [a, b, c] in cap_triangles(ring)? {
                triangle_record(&mut bytes, [vertex(a, 0.), vertex(c, 0.), vertex(b, 0.)]);
                triangle_record(&mut bytes, [vertex(a, 1.), vertex(b, 1.), vertex(c, 1.)]);
            }
            for a in 0..ring.len() {
                let b = (a + 1) % ring.len();
                triangle_record(&mut bytes, [vertex(a, 0.), vertex(b, 0.), vertex(b, 1.)]);
                triangle_record(&mut bytes, [vertex(a, 0.), vertex(b, 1.), vertex(a, 1.)]);
            }
        }
        let facets = ((bytes.len() - 84) / 50) as u32;
        bytes[80..84].copy_from_slice(&facets.to_le_bytes());
        let surface = oriented_cut_surface(&bytes, 1.)?;
        Ok((bytes, surface))
    }
}

#[derive(Serialize)]
struct PlanarCell {
    bounds_m: [[f32; 2]; 2],
    fluid_fraction: f32,
    value_index: Option<u32>,
}

#[derive(Serialize)]
struct PlanarFace {
    axis: u32,
    open_center_m: [f32; 2],
    open_length_m: f32,
    negative_cell: Option<u32>,
    positive_cell: Option<u32>,
}

#[derive(Serialize)]
struct GridReport {
    cell_edges_m: [Vec<f32>; 2],
    fluid_cells: usize,
    cut_cells: usize,
    sealed_cells: usize,
    solid_area_m2: f64,
    fluid_area_m2: f64,
    cells: Vec<PlanarCell>,
    faces: Vec<PlanarFace>,
}

fn grid_report(case: &PlanarCase, mesh: &LocalMesh) -> Result<GridReport, String> {
    Ok(GridReport {
        cell_edges_m: case.make_grid()?,
        fluid_cells: mesh.cells.len(),
        cut_cells: mesh
            .leaves
            .iter()
            .filter(|c| (0. ..1.).contains(&c.fluid_fraction) && c.fluid_fraction > 0.)
            .count(),
        sealed_cells: mesh
            .leaves
            .iter()
            .filter(|c| c.fluid_fraction > 0. && c.value_index.is_none())
            .count(),
        solid_area_m2: mesh.report.cut.integrated_solid_volume_m3,
        fluid_area_m2: mesh
            .cells
            .iter()
            .map(|c| f64::from(c.center_volume[3]))
            .sum(),
        cells: mesh
            .leaves
            .iter()
            .map(|c| PlanarCell {
                bounds_m: c.bounds_m.map(xy),
                fluid_fraction: c.fluid_fraction,
                value_index: c.value_index,
            })
            .collect(),
        faces: mesh
            .faces
            .iter()
            .map(|f| PlanarFace {
                axis: f.incidence[2],
                open_center_m: xy([f.center[0], f.center[1], f.center[2]]),
                open_length_m: f.measure[0],
                negative_cell: (f.incidence[0] != EXTERIOR).then_some(f.incidence[0]),
                positive_cell: (f.incidence[1] != EXTERIOR).then_some(f.incidence[1]),
            })
            .collect(),
    })
}

pub struct PlanarMacPlan {
    case: PlanarCase,
    plan: LocalMacPlan,
}

impl PlanarMacPlan {
    /// @entry Validate native XY geometry and assemble exact cut areas and apertures.
    pub fn prepare(json: &str) -> Result<Self, String> {
        let case: PlanarCase = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let kernel_case = case.kernel_case()?;
        let (bytes, surface) = case.geometry.cut_surface()?;
        let plan = LocalMacPlan::from_surface(&bytes, &surface, kernel_case, true)?;
        let plan = match case.boundary_conditions.inlet_profile {
            Some(InletProfile::Parabolic) => plan.with_planar_parabolic_inlet()?,
            None => plan,
        };
        Ok(Self { case, plan })
    }

    pub fn grid_json(&self) -> Result<String, String> {
        serde_json::to_string(&serde_json::json!({
            "format": "lightweight-cfd-planar-grid-v1",
            "case": self.case,
            "grid": grid_report(&self.case, self.plan.mesh())?,
        }))
        .map_err(|e| e.to_string())
    }

    pub async fn start(self) -> Result<PlanarMac, String> {
        Ok(PlanarMac {
            case: self.case,
            solver: self.plan.start().await?,
            steady: None,
        })
    }
}

pub struct PlanarMac {
    case: PlanarCase,
    solver: LocalMac,
    steady: Option<PlanarSteady>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarSteadyPolicy {
    window_steps: u32,
    sample_stride_steps: u32,
    consecutive_windows: u32,
    max_steps: u32,
    relative_change: f32,
    velocity_absolute_m_s: f32,
    pressure_absolute_pa: f32,
    flow_absolute_m2_s: f32,
}

#[derive(Serialize)]
struct SteadyWindow {
    end_step: u32,
    maximum_change: [f32; 4],
    allowed_change: [f32; 4],
    passed: bool,
}

#[derive(Serialize)]
struct PlanarSteady {
    policy: PlanarSteadyPolicy,
    status: &'static str,
    passing_streak: u32,
    windows: Vec<SteadyWindow>,
    #[serde(skip)]
    anchor: Vec<f32>,
}

impl PlanarSteady {
    fn measure(&self, current: &[f32], changes: &mut [f32; 4], scales: &mut [f32; 4]) {
        let end = current.len() - 4;
        for (base, value) in self.anchor[..end]
            .chunks_exact(4)
            .zip(current[..end].chunks_exact(4))
        {
            changes[0] = changes[0].max((value[0] - base[0]).hypot(value[1] - base[1]));
            changes[1] = changes[1].max((value[3] - base[3]).abs());
            scales[0] = scales[0].max(value[0].hypot(value[1])).max(base[0].hypot(base[1]));
            scales[1] = scales[1].max(value[3].abs()).max(base[3].abs());
        }
        for (channel, port) in [(2, end), (3, end + 2)] {
            changes[channel] = changes[channel].max((current[port] - self.anchor[port]).abs());
            scales[channel] = scales[channel].max(current[port].abs()).max(self.anchor[port].abs());
        }
    }
}

impl PlanarMac {
    pub fn accepted_steps(&self) -> u32 {
        self.solver.accepted_steps()
    }

    pub async fn advance(&mut self) -> Result<(), String> {
        if self.steady.is_some() {
            return Err("advance a monitored planar run by complete steady windows".into());
        }
        self.solver.advance().await
    }

    /// @entry Monitor changes in the accepted XY field and both port fluxes.
    pub async fn start_steady(&mut self, settings: &str) -> Result<(), String> {
        let policy: PlanarSteadyPolicy = serde_json::from_str(settings).map_err(|e| e.to_string())?;
        if self.accepted_steps() != 0 || self.steady.is_some() {
            return Err("start the planar steady monitor once, before advancing".into());
        }
        let ramp = self.case.boundary_conditions.inlet_ramp_steps;
        if policy.window_steps == 0 || policy.sample_stride_steps == 0 ||
            policy.window_steps % policy.sample_stride_steps != 0 || policy.consecutive_windows == 0 ||
            policy.max_steps.saturating_sub(ramp) / policy.window_steps < policy.consecutive_windows ||
            ![policy.relative_change, policy.velocity_absolute_m_s, policy.pressure_absolute_pa,
                policy.flow_absolute_m2_s].iter().all(|v| v.is_finite() && *v > 0.) {
            return Err("invalid planar steady sampling policy or tolerances".into());
        }
        // The first monitored step uses the full inlet speed. The ramp still
        // counts against the budget and uses the same acceptance checks.
        for _ in 0..ramp {
            self.solver.advance().await?;
        }
        self.steady = Some(PlanarSteady {
            policy,
            status: "running",
            passing_streak: 0,
            windows: vec![],
            anchor: self.solver.read_cells_and_ports().await?,
        });
        Ok(())
    }

    pub async fn advance_steady_window(&mut self) -> Result<bool, String> {
        let mut monitor = self.steady.take().ok_or("start the planar steady monitor first")?;
        let result = self.advance_window(&mut monitor).await;
        if result.is_err() {
            monitor.status = "failed";
        }
        self.steady = Some(monitor);
        result
    }

    async fn advance_window(&mut self, monitor: &mut PlanarSteady) -> Result<bool, String> {
        if monitor.status != "running" {
            return Ok(false);
        }
        let p = &monitor.policy;
        let steps = p.window_steps.min(p.max_steps - self.accepted_steps());
        let mut changes = [0.; 4];
        let mut scales = [0.; 4];
        let mut value = Vec::new();
        for i in 1..=steps {
            self.solver.advance().await?;
            if i % p.sample_stride_steps == 0 || i == steps {
                value = self.solver.read_cells_and_ports().await?;
                monitor.measure(&value, &mut changes, &mut scales);
            }
        }
        let abs = [p.velocity_absolute_m_s, p.pressure_absolute_pa, p.flow_absolute_m2_s, p.flow_absolute_m2_s];
        let allowed = std::array::from_fn(|i| abs[i] + p.relative_change * scales[i]);
        // Require the combined departures of the confirmation windows to fit
        // one tolerance, so small window-to-window drift cannot accumulate.
        let n = p.consecutive_windows as usize;
        let prior = monitor.windows.iter().rev().take(n - 1);
        let combined = prior.fold(changes, |a, w| std::array::from_fn(|i| a[i] + w.maximum_change[i]));
        let passed = steps == p.window_steps && changes.iter().zip(allowed).all(|(a,b)| *a <= b);
        monitor.passing_streak = if passed { (monitor.passing_streak + 1).min(p.consecutive_windows) } else { 0 };
        monitor.anchor = value;
        monitor.windows.push(SteadyWindow {end_step: self.accepted_steps(), maximum_change: changes, allowed_change: allowed, passed});
        if monitor.passing_streak == p.consecutive_windows &&
            combined.iter().zip(allowed).all(|(a,b)| *a <= b) {
            monitor.status = "settled";
        } else if self.accepted_steps() == p.max_steps {
            monitor.status = "budget_exhausted";
        }
        Ok(monitor.status == "running")
    }

    pub fn steady_progress_json(&self) -> Result<String, String> {
        let gate = self.steady.as_ref().ok_or("no planar steady monitor")?;
        serde_json::to_string(&serde_json::json!({
            "step": self.accepted_steps(),
            "status": gate.status,
            "passing_streak": gate.passing_streak,
            "consecutive_windows": gate.policy.consecutive_windows,
        })).map_err(|e| e.to_string())
    }

    /// @entry Export XY cell fields and optional accepted shared-face fluxes.
    pub async fn snapshot_json(&self, face_fields: bool) -> Result<String, String> {
        let mesh = self.solver.mesh();
        let data = self.solver.read_cells_and_ports().await?;
        let (cells, ports) = data.split_at(mesh.cells.len() * 4);
        let grid = grid_report(&self.case, mesh)?;
        let (last, peak, projection_iterations_dispatched, check_readbacks) =
            self.solver.step_checks();
        let mut result = serde_json::json!({
            "format": "lightweight-cfd-planar-field-v1",
            "solver_revision": crate::solver_revision(),
            "device": self.solver.device_name(),
            "case": self.case,
            "grid": grid,
            "step": self.accepted_steps(),
            "time_s": f64::from(self.case.time_step_s) * f64::from(self.accepted_steps()),
            "divergence_tolerance_s_inv": self.case.max_fractional_volume_imbalance_per_step / self.case.time_step_s,
            "last": last,
            "peak": peak,
            "projection_iterations_dispatched": projection_iterations_dispatched,
            "check_readbacks": check_readbacks,
            "inlet_flux_m2_s": ports[0],
            "outlet_flux_m2_s": ports[2],
            "cell_field": cells.chunks_exact(4).map(|v| [v[0],v[1],v[3]]).collect::<Vec<_>>(),
        });
        if face_fields {
            let values = self.solver.read_face_state().await?;
            let mut rows = Vec::with_capacity(mesh.faces.len());
            for (f, v) in mesh.faces.iter().zip(values.chunks_exact(8)) {
                if !v[4].is_finite() || !v[5].is_finite() {
                    return Err("non-finite planar face result".into());
                }
                rows.push([v[4], v[4] * f.measure[0], v[5]]);
            }
            result["face_field"] = serde_json::json!(rows);
        }
        if let Some(steady) = &self.steady {
            result["steady"] = serde_json::to_value(steady).map_err(|e| e.to_string())?;
        }
        serde_json::to_string(&result).map_err(|e| e.to_string())
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn planar_mac_grid_json(case: &str) -> Result<String, String> {
    PlanarMacPlan::prepare(case)?.grid_json()
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct PlanarMacSession(PlanarMac);

    #[wasm_bindgen]
    impl PlanarMacSession {
        pub async fn open(case: &str) -> Result<PlanarMacSession, String> {
            Ok(PlanarMacSession(
                PlanarMacPlan::prepare(case)?.start().await?,
            ))
        }

        pub async fn advance(&mut self, steps: u32) -> Result<(), String> {
            for _ in 0..steps {
                self.0.advance().await?;
            }
            Ok(())
        }

        pub async fn snapshot_json(&self, face_fields: bool) -> Result<String, String> {
            self.0.snapshot_json(face_fields).await
        }

        pub async fn start_steady(&mut self, settings: &str) -> Result<(), String> {
            self.0.start_steady(settings).await
        }

        pub async fn advance_steady_window(&mut self) -> Result<bool, String> {
            self.0.advance_steady_window().await
        }

        pub fn steady_progress_json(&self) -> Result<String, String> {
            self.0.steady_progress_json()
        }
    }
}
