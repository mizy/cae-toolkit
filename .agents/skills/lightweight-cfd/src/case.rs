//! Versioned, SI input shared by the native and WebAssembly entry points.
#[cfg(target_arch = "wasm32")]
use super::Solver;
use super::{ThermalCase, DT, NX, NY, NZ};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

fn default_dx() -> f32 {
    0.01 / crate::GRID_FACTOR as f32
}
fn default_dt() -> f32 {
    DT
}
fn default_imbalance_limit() -> f32 {
    DT * super::DIV_TOL
}

#[derive(Debug, Serialize)]
pub struct RasterInfo {
    pub solid_cells: u32,
    pub fluid_cells: u32,
    pub cell_count_basis: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub area_m2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raster_area_m2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub area_error_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raster_volume_m3: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_volume_m3: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume_error_fraction: Option<f64>,
}

/// Original physical mesh metadata. The validated voxel runs are the replay input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshSource {
    pub source_fnv1a64: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster_fnv1a64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_bounds_m: Option<[[f64; 3]; 2]>,
    #[serde(default)]
    pub translation_m: [f64; 3],
    pub triangle_count: usize,
    pub bounds_m: [[f64; 3]; 2],
    pub mesh_volume_m3: f64,
    pub cell_size_m: f32,
    pub scale_to_m: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Geometry {
    Empty,
    /// Sorted, non-overlapping (first linear index, cell count) rows in
    /// x-fast full-volume order, including runs that cross row boundaries.
    VoxelBody {
        solid_runs: Vec<[u32; 2]>,
    },
    Block {
        x_min_m: f32,
        x_max_m: f32,
        y_min_m: f32,
        y_max_m: f32,
    },
    /// A simple (possibly concave) cross-section extruded along the periodic span.
    Polygon {
        vertices_m: Vec<[f32; 2]>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wall {
    Slip,
    NoSlip,
    Ground,
}

/// Tangential boundary condition on the sealed test-section faces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TunnelWall {
    Slip,
    NoSlip,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindTunnel {
    pub floor: TunnelWall,
    pub ceiling: TunnelWall,
    pub sides: TunnelWall,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurbulentWall {
    /// Equivalent sand-grain roughness. Zero specifies a hydraulically smooth wall.
    #[serde(default)]
    pub roughness_m: f32,
    /// Apply the wall law only to the physical floor of a wind tunnel.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub floor_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Inlet {
    Uniform,
    Parabolic,
    Pressure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Span {
    Plane,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pressure {
    Learned,
    Rbf,
    Baseline,
}

/// Molecular viscous wall flux on the Cartesian MAC grid. Legacy replays use linear reflection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallFlux {
    #[default]
    Linear,
    Quadratic,
}

impl WallFlux {
    fn is_linear(&self) -> bool {
        *self == Self::Linear
    }
}

/// Subgrid-scale stress for the graded, isothermal MAC momentum equation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum Turbulence {
    Smagorinsky { coefficient: f32 },
    KOmegaSst {
        #[serde(default = "default_turbulence_intensity")]
        intensity: f32,
        #[serde(default = "default_turbulence_length_m")]
        length_m: f32,
    },
}

fn default_turbulence_intensity() -> f32 {
    0.005
}

fn default_turbulence_length_m() -> f32 {
    0.1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowCase {
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_cells: Option<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_edges_m: Option<[Vec<f32>; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_flow: Option<crate::InitialFlow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wake_pulse: Option<crate::WakePulse>,
    #[serde(default = "default_dx")]
    pub cell_size_m: f32,
    #[serde(default = "default_dt")]
    pub time_step_s: f32,
    /// Maximum absolute cell divergence times the physical step (dimensionless).
    #[serde(default = "default_imbalance_limit")]
    pub max_fractional_volume_imbalance_per_step: f32,
    pub geometry: Geometry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_mesh: Option<MeshSource>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub immersed_wall: Option<crate::ImmersedWall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<ThermalCase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulence: Option<Turbulence>,
    pub density_kg_m3: f32,
    pub kinematic_viscosity_m2_s: f32,
    #[serde(default)]
    pub inlet_speed_m_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inlet_pressure_pa: Option<f32>,
    /// Prescribed inlet velocity multipliers in y-fast (y,z) order.
    /// Open faces have area-weighted mean one. Closed duct faces have zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axial_inlet_profile: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind_tunnel: Option<WindTunnel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turbulent_wall: Option<TurbulentWall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cut_geometry: Option<crate::CutGeometry>,
    pub wall: Wall,
    #[serde(default, skip_serializing_if = "WallFlux::is_linear")]
    pub wall_flux: WallFlux,
    pub inlet: Inlet,
    pub span: Span,
    pub outlet_pressure_pa: f32,
    pub pressure: Pressure,
}

pub(crate) fn mask_fingerprint(mask: impl IntoIterator<Item = u8>) -> String {
    let hash = mask.into_iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("fnv1a64-{hash:016x}")
}

/// @entry Compare the two solid occupancy masks on the same physical lattice.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn compare_rasters_json(a: &str, b: &str) -> Result<String, String> {
    let a = FlowCase::parse(a)?;
    let b = FlowCase::parse(b)?;
    let matched = a.cell_size_m == b.cell_size_m && a.cell_edges_m == b.cell_edges_m;
    let changed = matched.then(|| {
        a.volume_mask()
            .iter()
            .zip(b.volume_mask())
            .filter(|(left, right)| **left != *right)
            .count()
    });
    Ok(serde_json::json!({"same_physical_lattice":matched,"input_geometry_differs":a.geometry!=b.geometry || a.source_mesh!=b.source_mesh || a.immersed_wall!=b.immersed_wall || a.cut_geometry!=b.cut_geometry,
        "changed_solid_cells":changed,"physical_cell_count":NX*NY*NZ}).to_string())
}

impl Default for FlowCase {
    fn default() -> Self {
        Self {
            version: 1,
            cell_edges_m: None,
            grid_cells: ([NX, NY, NZ] != [96, 40, 8]).then_some([NX, NY, NZ]),
            initial_flow: None,
            wake_pulse: None,
            source_mesh: None,
            immersed_wall: None,
            thermal: None,
            turbulence: None,
            cell_size_m: default_dx(),
            time_step_s: default_dt(),
            max_fractional_volume_imbalance_per_step: default_imbalance_limit(),
            geometry: Geometry::Block {
                x_min_m: 0.22,
                x_max_m: 0.30,
                y_min_m: 0.17,
                y_max_m: 0.25,
            },
            density_kg_m3: 1.,
            kinematic_viscosity_m2_s: 0.0008,
            inlet_speed_m_s: 1.,
            inlet_pressure_pa: None,
            axial_inlet_profile: None,
            wind_tunnel: None,
            turbulent_wall: None,
            cut_geometry: None,
            wall: Wall::Slip,
            wall_flux: WallFlux::Linear,
            inlet: Inlet::Uniform,
            span: Span::Plane,
            outlet_pressure_pa: 0.,
            pressure: Pressure::Learned,
        }
    }
}

pub(super) type Point = [f64; 2];

pub(super) fn edges(points: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
}

pub(super) fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}
fn aligned(a: Point, b: Point, p: Point) -> bool {
    cross(a, b, p) == 0. && (0..2).all(|d| p[d] >= a[d].min(b[d]) && p[d] <= a[d].max(b[d]))
}
pub(super) fn overlap(a: Point, b: Point, c: Point, d: Point) -> bool {
    cross(a, b, c) * cross(a, b, d) < 0. && cross(c, d, a) * cross(c, d, b) < 0.
        || aligned(a, b, c)
        || aligned(a, b, d)
        || aligned(c, d, a)
        || aligned(c, d, b)
}

pub(super) fn signed_area(points: &[Point]) -> f64 {
    let Some(&origin) = points.first() else { return 0.; };
    edges(points).map(|(a, b)| cross(origin, a, b)).sum::<f64>() * 0.5
}

pub(super) fn validate_simple_polygon(points: &[Point]) -> Result<(), String> {
    if points.len() < 3 || points.iter().flatten().any(|x| !x.is_finite()) {
        return Err("polygon needs at least three distinct finite vertices".into());
    }
    for (i, (a, b)) in edges(points).enumerate() {
        if a == b {
            return Err("polygon contains a zero-length edge; omit the repeated closing vertex".into());
        }
        for (j, (c, d)) in edges(points).enumerate().skip(i + 2) {
            if i == 0 && j == points.len() - 1 {
                continue;
            }
            if overlap(a, b, c, d) {
                return Err("polygon boundary intersects itself".into());
            }
        }
    }
    if signed_area(points) == 0. {
        return Err("obstacle has zero area".into());
    }
    Ok(())
}

impl Geometry {
    fn polygon(&self) -> Vec<Point> {
        match self {
            Self::Empty | Self::VoxelBody { .. } => Vec::new(),
            Self::Block {
                x_min_m,
                x_max_m,
                y_min_m,
                y_max_m,
            } => vec![
                [*x_min_m, *y_min_m],
                [*x_max_m, *y_min_m],
                [*x_max_m, *y_max_m],
                [*x_min_m, *y_max_m],
            ]
            .into_iter()
            .map(|p| p.map(f64::from))
            .collect(),
            Self::Polygon { vertices_m } => vertices_m.iter().map(|p| p.map(f64::from)).collect(),
        }
    }
    fn validate_shape(&self, dx: f64) -> Result<(), String> {
        if let Self::VoxelBody { solid_runs } = self {
            let mut previous_end = 0;
            for &[start, count] in solid_runs {
                let end = start.checked_add(count).ok_or("voxel run index overflow")?;
                if count == 0 || start < previous_end || end > NX * NY * NZ {
                    return Err("solid_runs must be ordered, disjoint, positive-length and within the full volume".into());
                }
                previous_end = end;
            }
            if solid_runs.is_empty() {
                return Err("voxel body has no occupied cells".into());
            }
            return Ok(());
        }
        if matches!(self, Self::Empty) {
            return Ok(());
        }
        if let Self::Block {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } = self
        {
            if x_min_m >= x_max_m || y_min_m >= y_max_m {
                return Err("block bounds must have positive width and height".into());
            }
        }
        let points = self.polygon();
        if points.len() < 3 {
            return Err("polygon needs at least three distinct vertices".into());
        }
        // This v1 domain has four prescribed exterior patches. Obstacles live
        // strictly inside it; attaching geometry to a patch changes that contract.
        if points
            .iter()
            .any(|p| !(0. < p[0] && p[0] < NX as f64 * dx && 0. < p[1] && p[1] < NY as f64 * dx))
        {
            return Err(format!(
                "obstacle vertices must be inside the {} m × {} m domain",
                NX as f64 * dx,
                NY as f64 * dx
            ));
        }
        validate_simple_polygon(&points)
    }
    pub fn area_m2(&self) -> f64 {
        edges(&self.polygon())
            .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
            .sum::<f64>()
            .abs()
            * 0.5
    }
}

impl FlowCase {
    pub(crate) fn uses_axial_duct(&self) -> bool {
        self.axial_inlet_profile.is_some() && self.wind_tunnel.is_none()
    }

    pub fn divergence_tolerance_per_s(&self) -> f32 {
        self.max_fractional_volume_imbalance_per_step / self.time_step_s
    }
    pub(crate) fn refine_projection(&self) -> bool {
        self.max_fractional_volume_imbalance_per_step < default_imbalance_limit()
    }

    /// @entry Parse and validate a complete case before any device allocation.
    pub fn parse(json: &str) -> Result<Self, String> {
        let case: Self =
            serde_json::from_str(json).map_err(|e| format!("invalid case JSON: {e}"))?;
        case.validate()?;
        Ok(case)
    }
    pub fn is_reference_square(&self) -> bool {
        let Geometry::Block {
            x_min_m,
            x_max_m,
            y_min_m,
            y_max_m,
        } = self.geometry
        else {
            return false;
        };
        [x_min_m, x_max_m, y_min_m, y_max_m]
            .iter()
            .zip([22., 30., 17., 25.])
            .all(|(&v, k)| (v / self.cell_size_m - k).abs() < 1e-4)
    }
    pub(crate) fn has_initial_velocity(&self) -> bool {
        self.initial_flow.is_some() || self.wake_pulse.is_some()
    }
    pub fn is_volumetric(&self) -> bool {
        matches!(self.geometry, Geometry::VoxelBody { .. })
    }
    pub fn volume_mask(&self) -> Vec<u32> {
        if let Geometry::VoxelBody { solid_runs } = &self.geometry {
            let mut mask = vec![0; (NX * NY * NZ) as usize];
            for &[start, count] in solid_runs {
                if let Some(run) =
                    mask.get_mut(start as usize..start.saturating_add(count) as usize)
                {
                    run.fill(1);
                }
            }
            mask
        } else {
            self.solid_mask().repeat(NZ as usize)
        }
    }
    /// Row-major fluid/solid mask from physical coordinates. Orientation independent.
    pub fn solid_mask(&self) -> Vec<u32> {
        if self.is_volumetric() {
            let mid = (NX * NY * (NZ / 2)) as usize;
            return self.volume_mask()[mid..mid + (NX * NY) as usize].to_vec();
        }
        let dx = f64::from(self.cell_size_m);
        let mut mask = vec![0; (NX * NY) as usize];
        let polygon = self.geometry.polygon();
        if polygon.is_empty() {
            return mask;
        }
        // Scan each row once, filling odd-even interior intervals at cell centres.
        for j in 0..NY {
            let y = (j as f64 + 0.5) * dx;
            let mut xs: Vec<_> = edges(&polygon)
                .filter(|(a, b)| (a[1] > y) != (b[1] > y))
                .map(|(a, b)| a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
                .collect();
            xs.sort_by(f64::total_cmp);
            for pair in xs.chunks_exact(2) {
                for i in 0..NX {
                    let x = (i as f64 + 0.5) * dx;
                    if pair[0] <= x && x < pair[1] {
                        mask[(j * NX + i) as usize] = 1;
                    }
                }
            }
        }
        mask
    }
    pub fn raster_info(&self) -> RasterInfo {
        let h = f64::from(self.cell_size_m);
        if self.is_volumetric() {
            let count = self.volume_mask().iter().sum();
            let volume = if self.cell_edges_m.is_some() {
                self.volume_mask()
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| **m != 0)
                    .map(|(i, _)| {
                        f64::from(self.width(0, i % NX as usize))
                            * f64::from(self.width(1, i / NX as usize % NY as usize))
                            * f64::from(self.width(2, i / (NX * NY) as usize))
                    })
                    .sum()
            } else {
                f64::from(count) * h.powi(3)
            };
            let input = self.source_mesh.as_ref().map(|s| s.mesh_volume_m3);
            return RasterInfo {
                solid_cells: count,
                fluid_cells: NX * NY * NZ - count,
                cell_count_basis: "full_volume",
                area_m2: None,
                raster_area_m2: None,
                area_error_fraction: None,
                input_volume_m3: input,
                raster_volume_m3: Some(volume),
                volume_error_fraction: input.map(|v| (volume - v) / v),
            };
        }
        let count = self.solid_mask().iter().sum();
        let area = self.geometry.area_m2();
        let raster_area = f64::from(count) * h * h;
        RasterInfo {
            solid_cells: count,
            fluid_cells: NX * NY - count,
            cell_count_basis: "one_xy_plane",
            area_m2: Some(area),
            raster_area_m2: Some(raster_area),
            area_error_fraction: Some(if area > 0. {
                (raster_area - area) / area
            } else {
                0.
            }),
            raster_volume_m3: None,
            input_volume_m3: None,
            volume_error_fraction: None,
        }
    }
    pub(crate) fn diffusion_number_factor(&self) -> f32 {
        let transverse = if self.span == Span::Full { 2. } else { 1. };
        // Normal centred diffusion contributes 2. For the quadratic wall row the
        // diagonal and off-diagonal magnitudes are 4.5 and 1.5, giving (4.5+1.5)/2.
        2. + transverse
            * if self.wall_flux == WallFlux::Quadratic {
                3.
            } else {
                2.
            }
    }

    pub(crate) fn parabolic_inlet_speed(&self, row: usize, mean: f32) -> f32 {
        if let Some(edges) = &self.cell_edges_m {
            let y = &edges[1];
            let height = y[NY as usize];
            let a = y[row] / height;
            let b = y[row + 1] / height;
            let mid = 0.5 * (a + b);
            // Strip average of 6 η (1 − η) over the rectilinear inlet face.
            return mean * (6. * mid * (1. - mid) - 0.5 * (b - a).powi(2));
        }
        let eta = (row as f32 + 0.5) / NY as f32;
        6. * mean * eta * (1. - eta)
    }

    /// Explicit inlet advection plus viscous diffusion screening for this dt/h.
    /// Local speeds around an obstruction can exceed the prescribed inlet.
    pub fn max_inlet_speed(&self) -> f32 {
        let peak = if let Some(profile) = &self.axial_inlet_profile {
            profile.iter().copied().fold(1., f32::max)
        } else if self.inlet == Inlet::Parabolic {
            1.5
        } else {
            1.
        };
        let h = f64::from(self.cell_size_m);
        ((h / f64::from(self.time_step_s)
            - f64::from(self.diffusion_number_factor()) * f64::from(self.kinematic_viscosity_m2_s)
                / h)
            / f64::from(peak)) as f32
    }
    pub(crate) fn kinematic_drive_drop(&self) -> f32 {
        self.inlet_pressure_pa.map_or(0., |p| {
            ((f64::from(p) - f64::from(self.outlet_pressure_pa)) / f64::from(self.density_kg_m3))
                as f32
        })
    }

    pub fn validate_speed(&self, speed: f32) -> Result<(), String> {
        let limit = self.max_inlet_speed();
        if self.inlet == Inlet::Pressure {
            if speed != 0. {
                return Err(
                    "a prescribed pressure inlet requires inlet_speed_m_s = 0 or omission".into(),
                );
            }
            if limit < 0. {
                return Err("viscous diffusion exceeds the explicit time-step limit".into());
            }
            return Ok(());
        }
        let valid_sign = speed > 0. || (speed == 0. && self.thermal.is_some());
        if speed.is_finite() && valid_sign && speed <= limit {
            return Ok(());
        }
        let sign = if self.thermal.is_some() {
            "nonnegative"
        } else {
            "positive"
        };
        Err(format!("inlet speed must be finite, {sign} and within explicit CFL/diffusion limit ({limit} m/s)"))
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.grid_cells.unwrap_or([96, 40, 8]) != [NX, NY, NZ] {
            return Err("case lattice does not match this solver build".into());
        }
        if crate::GRID_FACTOR > 1
            && !(self.is_volumetric()
                && self.span == Span::Full
                && self.thermal.is_none()
                && self.inlet == Inlet::Uniform
                && self.initial_flow.is_none())
        {
            return Err("refined lattice supports isothermal full-span voxel bodies with a uniform velocity inlet from rest".into());
        }
        self.validate_metric()?;
        if self.wind_tunnel.is_some()
            && !(self.cell_edges_m.is_some()
                && self.wake_pulse.is_none()
                && self.inlet == Inlet::Uniform)
        {
            return Err("wind_tunnel requires a rectilinear full-span case with a prescribed velocity inlet".into());
        }
        if let Some(wall) = self.turbulent_wall {
            if self.cell_edges_m.is_none() || self.immersed_wall.is_some() {
                return Err("turbulent_wall requires rectilinear wall fluxes and no immersed direct forcing".into());
            }
            if wall.floor_only
                && !self.wind_tunnel.is_some_and(|tunnel| tunnel.floor == TunnelWall::NoSlip)
            {
                return Err("turbulent_wall.floor_only requires a no-slip wind-tunnel floor".into());
            }
            crate::turbulent_wall::validate_roughness(wall.roughness_m, 0.5 * self.cell_size_m)?;
        }
        if self.cut_geometry.is_some() && (!self.uses_axial_duct() || self.turbulence.is_some()) {
            return Err("cut_geometry requires a rectilinear axial duct with inlet apertures and supports molecular or wall-modeled transport".into());
        }
        if self.uses_axial_duct()
            && !(self.cell_edges_m.is_some()
                && self.inlet == Inlet::Uniform
                && self.wall == Wall::NoSlip
                && self.immersed_wall.is_none()
                && self.wake_pulse.is_none())
        {
            return Err("axial duct openings require an isothermal rectilinear voxel case with a prescribed inlet and no-slip walls".into());
        }
        if let (Some(_), Some(profile)) = (self.wind_tunnel, &self.axial_inlet_profile) {
            crate::rectilinear::validate_axial_inlet(self, profile, None)?;
        }
        if let Some(turbulence) = self.turbulence {
            if self.cell_edges_m.is_none() {
                return Err("turbulence requires the rectilinear volume solver".into());
            }
            match turbulence {
                Turbulence::Smagorinsky { coefficient } => {
                    if !(coefficient > 0. && coefficient <= 1. && (coefficient * coefficient).is_normal()) {
                        return Err(
                            "Smagorinsky coefficient must be greater than zero and at most one".into(),
                        );
                    }
                }
                Turbulence::KOmegaSst { intensity, length_m } => {
                    if self.immersed_wall.is_some() || self.cut_geometry.is_some() {
                        return Err(
                            "k-omega SST currently requires voxel walls without immersed or cut geometry"
                                .into(),
                        );
                    }
                    if !(intensity > 0. && intensity < 1.) {
                        return Err("k-omega SST intensity must be between zero and one".into());
                    }
                    if !(length_m.is_finite() && length_m > 0.) {
                        return Err("k-omega SST length_m must be finite and positive".into());
                    }
                }
            }
        }
        if self.wall == Wall::Ground && self.cell_edges_m.is_none() {
            return Err("ground-only wall requires the rectilinear volume solver".into());
        }
        if self.version != 1 {
            return Err(format!("unsupported case version {}", self.version));
        }
        if !(self.density_kg_m3.is_finite() && self.density_kg_m3 > 0.) {
            return Err("density_kg_m3 must be finite and positive".into());
        }
        if !(self.kinematic_viscosity_m2_s.is_finite() && self.kinematic_viscosity_m2_s > 0.) {
            return Err("kinematic_viscosity_m2_s must be finite and positive".into());
        }
        let dx = self.cell_size_m;
        let dt = self.time_step_s;
        if !(dx > 0.
            && (dx * dx).is_normal()
            && dt > 0.
            && dt.is_normal()
            && (dx / dt).is_normal()
            && (dt / dx).is_normal())
        {
            return Err(
                "cell_size_m and time_step_s must be positive and usable at GPU f32 precision"
                    .into(),
            );
        }
        let limit = self.max_fractional_volume_imbalance_per_step;
        if !(limit > 0. && limit.is_normal() && self.divergence_tolerance_per_s().is_normal()) {
            return Err("max_fractional_volume_imbalance_per_step must be positive with a representable divergence tolerance".into());
        }
        self.validate_speed(self.inlet_speed_m_s)?;
        if !self.outlet_pressure_pa.is_finite() {
            return Err("outlet_pressure_pa must be finite".into());
        }
        if self.inlet == Inlet::Pressure {
            let pin = self
                .inlet_pressure_pa
                .ok_or("pressure inlet requires inlet_pressure_pa")?;
            let drop = self.kinematic_drive_drop();
            let acceleration = drop / (NX as f32 * dx);
            if !pin.is_finite()
                || !drop.is_finite()
                || !acceleration.is_finite()
                || !(dt * acceleration).is_finite()
            {
                return Err("pressure difference or acceleration outside GPU precision".into());
            }
            if self.pressure == Pressure::Rbf {
                return Err("the square RBF weights require a velocity inlet".into());
            }
        } else if self.inlet_pressure_pa.is_some() {
            return Err("inlet_pressure_pa requires a pressure inlet".into());
        }
        self.geometry.validate_shape(dx as f64)?;
        if self.is_volumetric() && self.span != Span::Full {
            return Err("voxel_body requires full span".into());
        }
        if let Some(wall) = &self.immersed_wall {
            wall.validate(self)?;
        }
        if let Some(source) = &self.source_mesh {
            let [lo, hi] = source.bounds_m;
            let domain = if self.cell_edges_m.is_some() {
                self.domain_size_m().map(f64::from)
            } else {
                [NX, NY, NZ].map(|n| f64::from(n) * f64::from(dx))
            };
            let physical_bounds = lo
                .into_iter()
                .zip(hi)
                .zip(domain)
                .all(|((a, b), extent)| a >= 0. && a < b && b <= extent);
            let fingerprint = source
                .source_fnv1a64
                .strip_prefix("fnv1a64-")
                .is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()));
            if source.original_bounds_m.is_none() && source.translation_m != [0.; 3] {
                return Err("source_mesh original_bounds_m required for translated input".into());
            }
            if let Some(bounds) = source.original_bounds_m {
                for (original, placed) in bounds.iter().zip(source.bounds_m) {
                    for axis in 0..3 {
                        let expected = original[axis] + source.translation_m[axis];
                        if !expected.is_finite()
                            || (placed[axis] - expected).abs() > 1e-6 * f64::from(dx)
                        {
                            return Err(
                                "source_mesh bounds do not match the recorded translation".into()
                            );
                        }
                    }
                }
            }
            if let Some(recorded) = &source.raster_fnv1a64 {
                let fingerprint = mask_fingerprint(self.volume_mask().into_iter().map(|v| v as u8));
                if *recorded != fingerprint {
                    return Err("voxel occupancy differs from the recorded STL raster".into());
                }
            }
            if !self.is_volumetric()
                || source.cell_size_m != dx
                || source.triangle_count == 0
                || !physical_bounds
                || !fingerprint
                || !(source.scale_to_m.is_finite() && source.scale_to_m > 0.)
                || !(source.mesh_volume_m3.is_finite() && source.mesh_volume_m3 > 0.)
            {
                return Err("invalid or stale source_mesh metadata; re-import the STL at the selected scale and cell size".into());
            }
        }
        if self.pressure == Pressure::Rbf
            && (self.span != Span::Plane || !self.is_reference_square())
        {
            return Err("RBF weights require the original square geometry and plane layout".into());
        }
        if let Some(thermal) = &self.thermal {
            thermal.validate(self)?;
        }
        if let Some(pulse) = &self.wake_pulse {
            pulse.faces(self)?;
        }
        if let Some(seed) = &self.initial_flow {
            seed.faces(self)?;
        }
        if matches!(self.geometry, Geometry::Empty) {
            return Ok(());
        }
        let nz = if self.is_volumetric() { NZ as usize } else { 1 };
        let mask = if nz > 1 {
            self.volume_mask()
        } else {
            self.solid_mask()
        };
        let nx = NX as usize;
        let ny = NY as usize;
        if let Some(cut) = &self.cut_geometry {
            let edges = self.cell_edges_m.as_ref().unwrap();
            let prepared = cut.prepare([nx, ny, nz], &mask, edges)?;
            if prepared.mask[..nx * ny].contains(&0)
                || prepared.mask[prepared.mask.len() - nx * ny..].contains(&0)
            {
                return Err("cut geometry must be separated from the periodic z seam by solid cells".into());
            }
            return prepared.validate_inlet_profile(self.axial_inlet_profile.as_ref().unwrap(), edges);
        }
        let solid_count = mask.iter().filter(|&&v| v != 0).count();
        if solid_count == 0 {
            return Err(format!(
                "obstacle has no occupied cells at {dx} m resolution"
            ));
        }
        let start = if self.uses_axial_duct() {
            crate::rectilinear::validate_axial_inlet(
                self,
                self.axial_inlet_profile.as_ref().unwrap(),
                Some(&mask),
            )?
        } else {
            let ground_contact = self.cell_edges_m.is_some()
                && self.wind_tunnel.map_or(self.wall == Wall::Ground, |t| t.floor == TunnelWall::NoSlip);
            if mask.iter().enumerate().any(|(i, &v)| {
                let x = i % nx;
                let y = i / nx % ny;
                let z = i / (nx * ny);
                v != 0 && ((y == 0 && !ground_contact) || y == ny - 1 || x == 0 || x == nx - 1
                    || (self.wind_tunnel.is_some() && (z == 0 || z + 1 == nz)))
            }) {
                return Err("rasterized obstacle touches an exterior boundary; leave a fluid-cell clearance".into());
            }
            0
        };
        let mut visited = vec![false; mask.len()];
        visited[start] = true;
        let mut todo = VecDeque::from([start]);
        let mut reached = 0;
        while let Some(i) = todo.pop_front() {
            reached += 1;
            let x = i % nx;
            let y = i / nx % ny;
            let plane = nx * ny;
            let neighbors = [
                (x > 0).then(|| i - 1),
                (x + 1 < nx).then_some(i + 1),
                (y > 0).then(|| i - nx),
                (y + 1 < ny).then_some(i + nx),
                (nz > 1 && (self.wind_tunnel.is_none() || i / plane + 1 < nz))
                    .then(|| (i + plane) % mask.len()),
                (nz > 1 && (self.wind_tunnel.is_none() || i >= plane))
                    .then(|| (i + mask.len() - plane) % mask.len()),
            ];
            for j in neighbors.into_iter().flatten() {
                if mask[j] == 0 && !visited[j] {
                    visited[j] = true;
                    todo.push_back(j);
                }
            }
        }
        if reached != mask.len() - solid_count {
            return Err("rasterization created an isolated fluid region".into());
        }
        Ok(())
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Solver {
    pub fn raster_info_json(json: &str) -> Result<String, wasm_bindgen::JsValue> {
        let info = FlowCase::parse(json)
            .map_err(|e| wasm_bindgen::JsValue::from_str(&e))?
            .raster_info();
        serde_json::to_string(&info).map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn square_roundtrip_and_raster() {
        let case = FlowCase::default();
        assert_eq!(
            FlowCase::parse(&serde_json::to_string(&case).unwrap()).unwrap(),
            case
        );
        assert_eq!(case.solid_mask().iter().sum::<u32>(), 64);
    }
    #[test]
    fn polygon_orientation_and_rejections() {
        let mut case = FlowCase::default();
        let mut v = vec![[0.12, 0.11], [0.34, 0.13], [0.25, 0.17], [0.15, 0.25]];
        case.geometry = Geometry::Polygon {
            vertices_m: v.clone(),
        };
        case.validate().unwrap();
        let mask = case.solid_mask();
        v.reverse();
        case.geometry = Geometry::Polygon { vertices_m: v };
        assert_eq!(mask, case.solid_mask());
        case.geometry = Geometry::Polygon {
            vertices_m: vec![[0.1, 0.1], [0.3, 0.3], [0.1, 0.3], [0.3, 0.1]],
        };
        assert!(case.validate().is_err());
        case.geometry = Geometry::Block {
            x_min_m: 0.111,
            x_max_m: 0.112,
            y_min_m: 0.111,
            y_max_m: 0.112,
        };
        assert!(case.validate().is_err());
    }
}
