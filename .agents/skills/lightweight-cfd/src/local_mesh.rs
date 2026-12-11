//! Static two-level Cartesian leaves and their shared, physical MAC faces.
use crate::cut_geometry::default_minimum_fluid_fraction;
use crate::stl::{oriented_cut_surface, CutSurface};
use crate::stl_cut::{clip_cut_lattice, Apertures};
use crate::{Geometry, StlCutDiagnostics, TunnelWall, WindTunnel};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ops::Range;

pub(super) const EXTERIOR: u32 = u32::MAX;
pub(super) const MAX_INCOMPRESSIBLE_MACH: f64 = 0.3;

/// Advect momentum on the shared faces of the staggered control volumes.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalMomentumScheme {
    /// First-order donor value.
    Upwind,
    /// Centered linear interpolation between the two neighbouring values.
    Linear,
    /// Second-order donor reconstruction with a local extremum limiter.
    LinearUpwind,
}

/// @entry Optional controller for physical transient steps on the local MAC mesh.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalAdaptiveTimeStep {
    pub target_cfl: f32,
    pub min_step_s: f32,
    pub max_step_s: f32,
}

/// @entry Inputs for a static two-level low-speed wind tunnel with a registered STL.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalMacCase {
    pub cell_edges_m: [Vec<f32>; 3],
    /// Maximum leaf count, including occupied leaves. Set it to the parent count for a control.
    pub max_cells: usize,
    /// Allocate the remaining leaf budget to a narrower wake after resolving the STL and clearance.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub narrow_wake_refinement: bool,
    pub wind_tunnel: WindTunnel,
    pub inlet_speed_m_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inlet_pressure_pa: Option<f32>,
    pub outlet_pressure_pa: f32,
    pub density_kg_m3: f32,
    /// Set for a gas case to check the incompressible Mach limit on every accepted face.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sound_speed_m_s: Option<f32>,
    pub kinematic_viscosity_m2_s: f32,
    pub time_step_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adaptive_time_step: Option<LocalAdaptiveTimeStep>,
    pub max_fractional_volume_imbalance_per_step: f32,
    pub inlet_ramp_steps: u32,
    /// Experimental transport directly on STL-clipped staggered control volumes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dual_momentum: bool,
    /// Select the cut-face advection scheme. The default is bounded linear upwind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub momentum_scheme: Option<LocalMomentumScheme>,
    /// Experimental bounded reconstruction of the dual-edge transported velocity.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dual_reconstruction: bool,
    /// Fit a bounded near-wall transport stencil at actual open-face centroids.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dual_centroid_reconstruction: bool,
    /// Retain the tangential wall traction of sealed fluid slivers on the two-level mesh.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub sealed_wall_transfer: bool,
    /// Use a bounded donor correction on shared cut-momentum transport edges.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cut_transport_correction: bool,
    /// Experimental WALE coefficient for the clipped staggered momentum graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wale_coefficient: Option<f32>,
    /// Static Smagorinsky coefficient for the clipped staggered momentum graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smagorinsky_coefficient: Option<f32>,
    /// Experimental volume-weighted interpolation of cell acceleration to a MAC face.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub volume_weighted_face_momentum: bool,
    pub scale_to_m: f32,
}

impl LocalMacCase {
    pub(super) fn uses_legacy_momentum_reconstruction(&self) -> bool {
        self.dual_reconstruction || self.dual_centroid_reconstruction || self.cut_transport_correction
    }

    pub(super) fn has_subgrid_stress(&self) -> bool {
        self.wale_coefficient.is_some() || self.smagorinsky_coefficient.is_some()
    }

    pub(super) fn uses_momentum_centroids(&self) -> bool {
        self.dual_centroid_reconstruction
            || matches!(
                self.momentum_scheme,
                Some(LocalMomentumScheme::Linear | LocalMomentumScheme::LinearUpwind)
            )
    }

    pub(super) fn fits_momentum_gradients(&self) -> bool {
        self.dual_centroid_reconstruction
            || self.momentum_scheme == Some(LocalMomentumScheme::LinearUpwind)
    }

    fn validate(&self, planar: bool) -> Result<[usize; 3], String> {
        if self.cell_edges_m.iter().enumerate().any(|(axis, edges)| {
            let minimum_edges = if planar && axis == 2 { 2 } else { 3 };
            edges.len() < minimum_edges
                || edges.iter().any(|x| !x.is_finite())
                || edges
                    .windows(2)
                    .any(|e| e[1] <= e[0] || !((e[1] - e[0]) * 0.5).is_normal())
        }) {
            return Err(
                "local MAC needs three strictly increasing finite parent edge arrays".into(),
            );
        }
        if ![
            self.density_kg_m3,
            self.time_step_s,
            self.max_fractional_volume_imbalance_per_step,
            self.scale_to_m,
        ]
        .into_iter()
        .all(|v| v.is_finite() && v > 0.)
            || ![self.inlet_speed_m_s, self.kinematic_viscosity_m2_s]
                .into_iter()
                .all(|v| v.is_finite() && v >= 0.)
            || !self.outlet_pressure_pa.is_finite()
            || self.inlet_pressure_pa.is_some_and(|p| {
                !(p - self.outlet_pressure_pa).is_finite()
                    || self.inlet_speed_m_s != 0.
                    || self.inlet_ramp_steps != 0
            })
        {
            return Err("invalid local MAC medium, inlet, time step, or pressure reference".into());
        }
        if let Some(adaptive) = self.adaptive_time_step {
            if planar || !adaptive.min_step_s.is_normal() || !adaptive.max_step_s.is_normal()
                || !(0. < adaptive.min_step_s && adaptive.min_step_s <= self.time_step_s
                    && self.time_step_s <= adaptive.max_step_s)
                || !(0. < adaptive.target_cfl && adaptive.target_cfl < 1.)
                || !(self.density_kg_m3 / adaptive.min_step_s).is_finite()
                || !(adaptive.max_step_s / self.time_step_s).is_finite()
                || !(adaptive.min_step_s / self.time_step_s).is_normal()
                || !(self.max_fractional_volume_imbalance_per_step / adaptive.max_step_s).is_normal()
            {
                return Err("adaptive_time_step requires a 3D transient case, 0 < target_cfl < 1 and bounds that include time_step_s".into());
            }
        }
        if self.momentum_scheme.is_some() {
            if !self.dual_momentum {
                return Err("momentum_scheme requires dual_momentum".into());
            }
            if self.uses_legacy_momentum_reconstruction() {
                return Err("momentum_scheme cannot be combined with a legacy dual transport reconstruction".into());
            }
        }
        if self.dual_reconstruction && !self.dual_momentum {
            return Err("dual_reconstruction requires dual_momentum".into());
        }
        if (self.sealed_wall_transfer || self.cut_transport_correction) && !self.dual_momentum {
            return Err("cut-wall transfer and cut transport require dual_momentum".into());
        }
        if self.cut_transport_correction
            && (self.dual_reconstruction || self.dual_centroid_reconstruction)
        {
            return Err("select one dual momentum transport reconstruction".into());
        }
        if self.dual_centroid_reconstruction && (!self.dual_momentum || self.dual_reconstruction) {
            return Err(
                "dual_centroid_reconstruction requires dual_momentum without dual_reconstruction"
                    .into(),
            );
        }
        if let Some(coefficient) = self.wale_coefficient {
            if !self.dual_momentum || !(coefficient > 0. && coefficient <= 1.) {
                return Err("wale_coefficient must be in (0, 1] and requires dual_momentum".into());
            }
        }
        if let Some(coefficient) = self.smagorinsky_coefficient {
            if self.wale_coefficient.is_some() {
                return Err(
                    "smagorinsky_coefficient and wale_coefficient are mutually exclusive".into(),
                );
            }
            if !self.dual_momentum
                || !(coefficient > 0. && coefficient <= 1. && coefficient.powi(2).is_normal())
            {
                return Err(
                    "smagorinsky_coefficient must be in (0, 1] and requires dual_momentum".into(),
                );
            }
        }
        if let Some(sound) = self.sound_speed_m_s {
            if !sound.is_finite() || sound <= 0. {
                return Err("local MAC sound_speed_m_s must be finite and positive".into());
            }
            if f64::from(self.inlet_speed_m_s) / f64::from(sound) > MAX_INCOMPRESSIBLE_MACH {
                return Err("local MAC inlet exceeds the incompressible Mach limit of 0.3".into());
            }
        }
        let dims = self.cell_edges_m.each_ref().map(|e| e.len() - 1);
        let parent_count = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        if !parent_count.is_some_and(|n| n <= self.max_cells && n <= u32::MAX as usize / 8) {
            return Err(
                "the local MAC budget must fit the parent grid and its 32-bit leaf indices".into(),
            );
        }
        Ok(dims)
    }
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Leaf {
    pub bounds_m: [[f32; 3]; 2],
    pub fluid_fraction: f32,
    pub level: u8,
    /// Index of the solved value. An absent value denotes solid or sealed fluid.
    pub value_index: Option<u32>,
}

#[derive(Clone, Copy)]
struct LatticeLeaf {
    lo: [usize; 3],
    hi: [usize; 3],
    cut_cell: Option<[usize; 3]>,
}

#[derive(Clone, Copy)]
pub(super) struct Cell {
    pub center_volume: [f32; 4],
    pub width_inv_diagonal: [f32; 4],
    pub cut_normal_area: [f32; 4],
    pub wall_conductance: [f32; 4],
    pub links: [u32; 4],
}

#[derive(Clone, Copy)]
pub(super) struct Face {
    /// The two cells and the positive normal axis. Ports have one exterior end.
    pub incidence: [u32; 4],
    /// Open area, inverse normal-distance, then cell interpolation weights
    /// (entry 2 is the speed multiplier on prescribed velocity inlets).
    pub measure: [f32; 4],
    pub center: [f32; 4],
}

#[derive(Serialize)]
pub(super) struct MeshReport {
    parent_grid: [usize; 3],
    parent_cells: usize,
    max_cells: usize,
    leaf_cells: usize,
    fluid_cells: usize,
    shared_faces: usize,
    pub(super) refined_parents: usize,
    fine_box_m: Option<[[f32; 3]; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wake_box_m: Option<[[f32; 3]; 2]>,
    requested_wake_end_m: f64,
    interface_coarse_sides: usize,
    interface_fine_faces: usize,
    maximum_interface_area_relative_error: f64,
    minimum_width_m: [f32; 3],
    estimated_inlet_transport_number: f32,
    inlet_open_area_m2: f64,
    outlet_open_area_m2: f64,
    sealed_small_cells: usize,
    sealed_fluid_volume_m3: f64,
    pub(crate) cut: StlCutDiagnostics,
    pub(crate) blockers: Vec<String>,
}

pub(super) struct LocalMesh {
    pub report: MeshReport,
    pub leaves: Vec<Leaf>,
    pub cells: Vec<Cell>,
    pub faces: Vec<Face>,
    pub links: Vec<u32>,
}

type Extent = [Range<usize>; 3];

fn area(width: [f32; 3], d: usize) -> f32 {
    width[(d + 1) % 3] * width[(d + 2) % 3]
}

fn index(q: [usize; 3], dim: [usize; 3]) -> usize {
    q[0] + dim[0] * (q[1] + dim[1] * q[2])
}

fn points(r: &Extent) -> impl Iterator<Item = [usize; 3]> + '_ {
    r[2].clone().flat_map(move |z| {
        r[1].clone()
            .flat_map(move |y| r[0].clone().map(move |x| [x, y, z]))
    })
}

fn axes_halved(edges: &[Vec<f32>; 3]) -> [Vec<f32>; 3] {
    edges.each_ref().map(|e| {
        e.windows(2)
            .flat_map(|w| [w[0], w[0] + (w[1] - w[0]) * 0.5])
            .chain(e.last().copied())
            .collect()
    })
}

fn refinement_regions(
    case: &LocalMacCase,
    dims: [usize; 3],
    bounds: [[f64; 3]; 2],
) -> Result<(Option<Extent>, Option<Extent>, f64), String> {
    let rear = bounds[1][0];
    let wake_end = rear + 0.75 * (rear - bounds[0][0]);
    let parent_cells = dims.iter().product::<usize>();
    if case.max_cells == parent_cells {
        return Ok((None, None, wake_end));
    }
    // Keep all STL intersections inside the block. One parent cell of fluid
    // provides clearance where the body does not meet a physical domain wall.
    let mut region = std::array::from_fn(|d| {
        let e = &case.cell_edges_m[d];
        let lo = e.partition_point(|&x| f64::from(x) <= bounds[0][d]);
        let hi = e.partition_point(|&x| f64::from(x) < bounds[1][d]);
        lo.saturating_sub(2)..(hi + 1).min(dims[d])
    });
    // Keep a near-floor body's full clearance on the fine level so a coarse
    // layer cannot split the jet between the vehicle and a stationary floor.
    let clearance = bounds[0][1] - f64::from(case.cell_edges_m[1][0]);
    if case.wind_tunnel.floor == TunnelWall::NoSlip && clearance <= bounds[1][1] - bounds[0][1] {
        region[1].start = 0;
    }
    let slice = region[1].len() * region[2].len();
    let capacity = (case.max_cells - parent_cells) / 7;
    let mandatory = region[0].len() * slice;
    if mandatory > capacity {
        return Err(format!(
            "the STL and its interface clearance require at least {} leaves; budget {}",
            parent_cells + 7 * mandatory,
            case.max_cells
        ));
    }
    let requested = case.cell_edges_m[0].partition_point(|&x| f64::from(x) < wake_end).min(dims[0]);
    if case.narrow_wake_refinement {
        // The STL box already includes an entire clearance layer past the rear.
        // Spend the remaining budget downstream within the body's span and height.
        let mut wake = region.clone();
        wake[0].start = region[0].end;
        for d in 1..3 {
            let edges = &case.cell_edges_m[d];
            if d != 1 || region[d].start > 0 {
                wake[d].start = edges.partition_point(|&x| f64::from(x) <= bounds[0][d])
                    .saturating_sub(1).max(region[d].start);
            }
            wake[d].end = edges.partition_point(|&x| f64::from(x) < bounds[1][d])
                .min(region[d].end);
        }
        let wake_slice = wake[1].len() * wake[2].len();
        let wake_layers = (capacity - mandatory).checked_div(wake_slice).unwrap_or(0);
        wake[0].end = requested.min(wake[0].start + wake_layers);
        let wake = (!wake[0].is_empty()).then_some(wake);
        return Ok((Some(region), wake, wake_end));
    }
    region[0].end = region[0].end.max(
        requested.min(region[0].start + capacity / slice),
    );
    Ok((Some(region), None, wake_end))
}

fn cartesian_area(axes: &[Vec<f32>; 3], lo: [usize; 3], hi: [usize; 3], d: usize) -> f32 {
    let [a, b] = [(d + 1) % 3, (d + 2) % 3];
    (axes[a][hi[a]] - axes[a][lo[a]]) * (axes[b][hi[b]] - axes[b][lo[b]])
}

fn opening(apertures: &[Apertures; 3], leaf: LatticeLeaf, d: usize, upper: bool) -> f32 {
    leaf.cut_cell.map_or(1., |mut q| {
        q[d] += usize::from(upper);
        apertures[d].get(q) as f32
    })
}

fn connect(face: Face, cells: &mut [Cell], faces: &mut Vec<Face>, counts: &mut [usize], pressure_inlet: bool) {
    let [lo, hi, axis, _] = face.incidence;
    for (cell, sign) in [(lo, 1.), (hi, -1.)] {
        if cell == EXTERIOR {
            continue;
        }
        let c = &mut cells[cell as usize];
        counts[cell as usize] += 1;
        c.cut_normal_area[axis as usize] -= sign * face.measure[0];
        if lo != EXTERIOR || pressure_inlet {
            c.width_inv_diagonal[3] += face.measure[0] * face.measure[1];
        }
    }
    faces.push(face);
}

/// @entry Build the budgeted leaf grid and own each open face exactly once.
pub(super) fn build_local_mesh(
    mesh: &CutSurface,
    stl: &[u8],
    case: &LocalMacCase,
) -> Result<LocalMesh, String> {
    build_mesh(mesh, stl, case, false)
}

pub(super) fn build_mesh(
    mesh: &CutSurface,
    source: &[u8],
    case: &LocalMacCase,
    planar: bool,
) -> Result<LocalMesh, String> {
    let dims = case.validate(planar)?;
    let parent_cells = dims.iter().product::<usize>();
    for (d, e) in case.cell_edges_m.iter().enumerate() {
        let [lower, upper] = [f64::from(e[0]), f64::from(e[dims[d]])];
        if mesh.bounds_m[0][d] < lower
            || mesh.bounds_m[1][d] > upper
            || (!case.dual_momentum
                && d == 0
                && (mesh.bounds_m[0][0] <= lower || mesh.bounds_m[1][0] >= upper))
        {
            return Err(format!(
                "registered STL exceeds the tunnel or obstructs a port on axis {d}"
            ));
        }
    }
    let (region, wake, wake_end) = refinement_regions(case, dims, mesh.bounds_m)?;
    let axes = axes_halved(&case.cell_edges_m);
    if axes
        .iter()
        .any(|edges| edges.windows(2).any(|w| w[0] >= w[1]))
    {
        return Err("parent cell has no distinct FP32 midpoint".into());
    }
    let physical_box = |r: &Extent| {
        [r.each_ref().map(|a| a.start), r.each_ref().map(|a| a.end)]
            .map(|q| std::array::from_fn(|d| case.cell_edges_m[d][q[d]]))
    };
    let fine_box_m = region.as_ref().map(physical_box);
    let wake_box_m = wake.as_ref().map(physical_box);
    let cut_axes = match &region {
        Some(r) => std::array::from_fn(|d| axes[d][2 * r[d].start..=2 * r[d].end].to_vec()),
        None => case.cell_edges_m.clone(),
    };
    let (geometry, apertures) = clip_cut_lattice(mesh, source, case.scale_to_m, &cut_axes, planar)?;
    let cut_dims = geometry.diagnostics.grid_cells;
    let mut fractions = vec![1.; cut_dims.iter().product()];
    let Geometry::VoxelBody { solid_runs } = &geometry.geometry else {
        return Err("cut geometry did not provide solid runs".into());
    };
    for &[start, length] in solid_runs {
        fractions[start as usize..(start + length) as usize].fill(0.);
    }
    for &(i, fraction) in &geometry.cut_geometry.fluid_volume_fractions {
        fractions[i] = fraction;
    }

    let refined_parents = region.iter().chain(&wake)
        .map(|r| r.iter().map(Range::len).product::<usize>()).sum::<usize>();
    let leaf_count = parent_cells + 7 * refined_parents;
    let half_dims = dims.map(|n| 2 * n);
    // The half-lattice is only a host-side ownership lookup. Neither its
    // cells nor its false grid lines are allocated to the pressure solver.
    let mut owner = vec![EXTERIOR; parent_cells * 8];
    let mut leaves = Vec::with_capacity(leaf_count);
    let mut lattice = Vec::with_capacity(leaf_count);
    let mut cells = Vec::with_capacity(leaf_count);
    let mut minimum_width = [f32::INFINITY; 3];
    let mut sealed_small_cells = 0;
    let mut sealed_fluid_volume = 0.;

    for parent in points(&dims.map(|d| 0..d)) {
        let contains = |r: &Extent| (0..3).all(|d| r[d].contains(&parent[d]));
        let near_body = region.as_ref().filter(|r| contains(r));
        let refined = near_body.is_some() || wake.as_ref().is_some_and(contains);
        let split = if refined { 2 } else { 1 };
        let width = 2 / split;
        for offset in points(&[0..split, 0..split, 0..split]) {
            let lo = std::array::from_fn(|d| 2 * parent[d] + offset[d]);
            let hi = lo.map(|x| x + width);
            // The separate wake starts beyond the closed STL. It has exact
            // rectangular fluid cells and needs no extra clipping lattice.
            let cut_cell = near_body.map(|r| std::array::from_fn(|d| lo[d] - 2 * r[d].start))
                .or_else(|| region.is_none().then_some(parent));
            let fraction = cut_cell.map_or(1., |q| fractions[index(q, cut_dims)]);
            let [a, b] = [lo, hi].map(|q| std::array::from_fn(|d| axes[d][q[d]]));
            let spacing: [f32; 3] = std::array::from_fn(|d| b[d] - a[d]);
            let volume = fraction * spacing.iter().product::<f32>();
            if !volume.is_finite() || (fraction > 0. && volume <= 0.) {
                return Err("local MAC cell volume is outside the supported FP32 range".into());
            }
            let value_index = if fraction >= default_minimum_fluid_fraction() {
                let value_index = cells.len() as u32;
                let center: [f32; 3] = std::array::from_fn(|d| a[d] + 0.5 * spacing[d]);
                for d in 0..3 {
                    minimum_width[d] = minimum_width[d].min(spacing[d]);
                }
                cells.push(Cell {
                    center_volume: [center[0], center[1], center[2], volume],
                    width_inv_diagonal: [spacing[0], spacing[1], spacing[2], 0.],
                    cut_normal_area: [0.; 4],
                    wall_conductance: [0.; 4],
                    links: [0; 4],
                });
                Some(value_index)
            } else {
                if fraction > 0. {
                    sealed_small_cells += 1;
                    sealed_fluid_volume += f64::from(volume);
                }
                None
            };
            for slot in points(&std::array::from_fn(|d| lo[d]..hi[d])) {
                owner[index(slot, half_dims)] = leaves.len() as u32;
            }
            lattice.push(LatticeLeaf { lo, hi, cut_cell });
            leaves.push(Leaf {
                bounds_m: [a, b],
                fluid_fraction: fraction,
                level: u8::from(refined),
                value_index,
            });
        }
    }

    let mut faces = Vec::new();
    let mut counts = vec![0; cells.len()];
    let mut inlet_area = 0.;
    let mut outlet_area = 0.;
    for (leaf, logical) in leaves.iter().zip(&lattice) {
        let Some(i) = leaf.value_index else { continue };
        let [lo, hi] = [logical.lo, logical.hi];
        let center = cells[i as usize].center_volume;
        for d in 0..3 {
            let u = (d + 1) % 3;
            let v = (d + 2) % 3;
            let full_area = cartesian_area(&axes, lo, hi, d);
            for upper in [false, true] {
                let edge = if upper { hi[d] } else { lo[d] };
                if !(edge == 0 || edge == half_dims[d]) {
                    continue;
                }
                let a = full_area * opening(&apertures, *logical, d, upper);
                let width = cells[i as usize].width_inv_diagonal[d];
                if d == 0 && a > 0. {
                    let mut location = center;
                    location[d] = axes[d][edge];
                    if planar {
                        let mut q = logical.cut_cell.expect("planar grid is single-level");
                        q[d] += usize::from(upper);
                        location[1] = apertures[0].center(q)[0] as f32;
                    }
                    let incidence = if upper {
                        outlet_area += f64::from(a);
                        [i, EXTERIOR, 0, 0]
                    } else {
                        inlet_area += f64::from(a);
                        [EXTERIOR, i, 0, 0]
                    };
                    connect(
                        Face {
                            incidence,
                            measure: [a, 2. / width, if upper { 0. } else { 1. }, 0.],
                            center: location,
                        },
                        &mut cells,
                        &mut faces,
                        &mut counts,
                        case.inlet_pressure_pa.is_some(),
                    );
                } else if d != 0 {
                    // The wall of the tunnel is separate from the STL wall;
                    // include its geometric aperture in the area-vector closure.
                    let c = &mut cells[i as usize];
                    c.cut_normal_area[d] -= if upper { a } else { -a };
                    let bc = match (d, upper) {
                        (1, false) => case.wind_tunnel.floor,
                        (1, true) => case.wind_tunnel.ceiling,
                        _ => case.wind_tunnel.sides,
                    };
                    if bc == TunnelWall::NoSlip {
                        c.wall_conductance[u] += 2. * a / width;
                        c.wall_conductance[v] += 2. * a / width;
                    }
                }
            }
            if hi[d] == half_dims[d] {
                continue;
            }
            let mut visited = [EXTERIOR; 4];
            let mut visited_count = 0;
            for q in lo[u]..hi[u] {
                for r in lo[v]..hi[v] {
                    let mut slot = lo;
                    (slot[d], slot[u], slot[v]) = (hi[d], q, r);
                    let neighbor = owner[index(slot, half_dims)];
                    if visited.contains(&neighbor) {
                        continue;
                    }
                    visited[visited_count] = neighbor;
                    visited_count += 1;
                    let Some(j) = leaves[neighbor as usize].value_index else {
                        continue;
                    };
                    let next = lattice[neighbor as usize];
                    let overlap_lo = std::array::from_fn(|k| lo[k].max(next.lo[k]));
                    let overlap_hi = std::array::from_fn(|k| hi[k].min(next.hi[k]));
                    let cut_open = opening(&apertures, *logical, d, true)
                        .min(opening(&apertures, next, d, false));
                    let a = cartesian_area(&axes, overlap_lo, overlap_hi, d) * cut_open;
                    if a <= 0. {
                        continue;
                    }
                    let mut location = [0.; 4];
                    location[d] = axes[d][hi[d]];
                    for k in [u, v] {
                        location[k] = axes[k][overlap_lo[k]]
                            + 0.5 * (axes[k][overlap_hi[k]] - axes[k][overlap_lo[k]]);
                    }
                    if planar && d < 2 {
                        let mut q = logical.cut_cell.expect("planar grid is single-level");
                        q[d] += 1;
                        let center = apertures[d].center(q);
                        location[u] = center[0] as f32;
                        location[v] = center[1] as f32;
                    }
                    let left = location[d] - center[d];
                    let right = cells[j as usize].center_volume[d] - location[d];
                    let inv_spacing = 1. / (left + right);
                    let (low_weight, high_weight) = if case.volume_weighted_face_momentum {
                        let low_volume = f64::from(cells[i as usize].center_volume[3]);
                        let high_volume = f64::from(cells[j as usize].center_volume[3]);
                        let total = low_volume + high_volume;
                        if total > 0. {
                            ((low_volume / total) as f32, (high_volume / total) as f32)
                        } else {
                            (right * inv_spacing, left * inv_spacing)
                        }
                    } else {
                        (right * inv_spacing, left * inv_spacing)
                    };
                    let transition = u32::from(leaf.level != leaves[neighbor as usize].level);
                    let coarse = if transition == 0 {
                        0
                    } else if leaf.level == 0 {
                        1
                    } else {
                        2
                    };
                    connect(
                        Face {
                            incidence: [i, j, d as u32, coarse],
                            measure: [a, inv_spacing, low_weight, high_weight],
                            center: location,
                        },
                        &mut cells,
                        &mut faces,
                        &mut counts,
                        case.inlet_pressure_pa.is_some(),
                    );
                }
            }
        }
    }

    let mut links = Vec::new();
    let mut offset = 0;
    for (c, count) in cells.iter_mut().zip(counts) {
        c.links = [offset as u32, count as u32, 0, 0];
        offset += count;
        c.width_inv_diagonal[3] = 1. / c.width_inv_diagonal[3];
    }
    links.resize(offset, 0);
    let mut offsets: Vec<_> = cells.iter().map(|c| c.links[0] as usize).collect();
    let mut interface = vec![[[0_f64; 2]; 6]; cells.len()];
    for (id, face) in faces.iter().enumerate() {
        let [lo, hi, d, coarse] = face.incidence;
        for cell in [lo, hi] {
            if cell != EXTERIOR {
                links[offsets[cell as usize]] = id as u32;
                offsets[cell as usize] += 1;
            }
        }
        if coarse > 0 {
            let (cell, side) = if coarse == 1 {
                (lo, 2 * d + 1)
            } else {
                (hi, 2 * d)
            };
            interface[cell as usize][side as usize][0] += f64::from(face.measure[0]);
            interface[cell as usize][side as usize][1] += 1.;
        }
    }
    let mut blockers = Vec::new();
    let diag = geometry.diagnostics;
    if !diag.multiple_wall_patch_cells.is_empty() || !diag.hidden_wall_cells.is_empty() {
        let source = if planar { "planar geometry" } else { "STL" };
        blockers.push(format!(
            "unresolved {source} cells in clipping lattice: {} separate patches, {} hidden walls",
            diag.multiple_wall_patch_cells.len(),
            diag.hidden_wall_cells.len()
        ));
    }
    let mut interface_coarse_sides = 0;
    let mut interface_fine_faces = 0;
    let mut maximum_interface_area_relative_error: f64 = 0.;
    for (sides, c) in interface.into_iter().zip(&cells) {
        let width = [
            c.width_inv_diagonal[0],
            c.width_inv_diagonal[1],
            c.width_inv_diagonal[2],
        ];
        for (side, [a, count]) in sides.into_iter().enumerate() {
            if count > 0. {
                interface_coarse_sides += 1;
                interface_fine_faces += count as usize;
                let whole = f64::from(area(width, side / 2));
                let mismatch = (a / whole - 1.).abs();
                maximum_interface_area_relative_error =
                    maximum_interface_area_relative_error.max(mismatch);
                if (count != 4. || mismatch > 2e-6) && !blockers.iter().any(|e| {
                    e == "the coarse/fine interface does not have four fully open matching subfaces"
                }) {
                    blockers.push(
                        "the coarse/fine interface does not have four fully open matching subfaces"
                            .into(),
                    );
                }
            }
        }
    }
    let mut reached = vec![false; cells.len()];
    let mut queue: VecDeque<_> = faces
        .iter()
        .filter_map(|f| (f.incidence[1] == EXTERIOR).then_some(f.incidence[0]))
        .collect();
    for &i in &queue {
        reached[i as usize] = true;
    }
    while let Some(i) = queue.pop_front() {
        let [start, count, ..] = cells[i as usize].links;
        for &id in &links[start as usize..(start + count) as usize] {
            let [lo, hi, ..] = faces[id as usize].incidence;
            let other = if lo == i { hi } else { lo };
            if other != EXTERIOR && !reached[other as usize] {
                reached[other as usize] = true;
                queue.push_back(other);
            }
        }
    }
    if inlet_area == 0. || outlet_area == 0. || reached.contains(&false) {
        blockers.push("every retained fluid region must reach the pressure outlet and both ports must be open".into());
    }
    if cells.iter().any(|c| !c.width_inv_diagonal[3].is_finite()) {
        blockers.push("non-finite pressure conductance on a retained fluid cell".into());
    }
    let estimated_inlet_transport_number =
        case.time_step_s * case.inlet_speed_m_s / minimum_width[0];
    Ok(LocalMesh {
        report: MeshReport {
            parent_grid: dims,
            parent_cells,
            max_cells: case.max_cells,
            leaf_cells: leaf_count,
            fluid_cells: cells.len(),
            shared_faces: faces.len(),
            refined_parents,
            fine_box_m,
            wake_box_m,
            requested_wake_end_m: wake_end,
            interface_coarse_sides,
            interface_fine_faces,
            maximum_interface_area_relative_error,
            minimum_width_m: minimum_width,
            estimated_inlet_transport_number,
            inlet_open_area_m2: inlet_area,
            outlet_open_area_m2: outlet_area,
            sealed_small_cells,
            sealed_fluid_volume_m3: sealed_fluid_volume,
            cut: diag,
            blockers,
        },
        leaves,
        cells,
        faces,
        links,
    })
}

/// @entry Return the actual coarse/fine meshes and their geometry diagnostics before any GPU work.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn local_grid_preview_json(
    stl: &[u8],
    case_json: &str,
    include_leaves: bool,
) -> Result<String, String> {
    let case: LocalMacCase = serde_json::from_str(case_json).map_err(|e| e.to_string())?;
    let surface = oriented_cut_surface(stl, case.scale_to_m)?;
    let mesh = build_local_mesh(&surface, stl, &case)?;
    #[derive(Serialize)]
    struct Preview<'a> {
        format: &'static str,
        case: &'a LocalMacCase,
        mesh: &'a MeshReport,
        #[serde(skip_serializing_if = "Option::is_none")]
        leaves: Option<&'a [Leaf]>,
    }
    serde_json::to_string(&Preview {
        format: "lightweight-cfd-local-grid-v1",
        case: &case,
        mesh: &mesh.report,
        leaves: include_leaves.then_some(mesh.leaves.as_slice()),
    })
    .map_err(|e| e.to_string())
}
