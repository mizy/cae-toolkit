//! Geometric cell volumes and shared apertures for a closed triangle surface.
//!
//! Project the oriented triangles along each of the three Cartesian axes.
//! For any transverse point, the sum of signed crossings downstream is 1
//! inside the solid and 0 outside. Integrating these signed projections
//! gives the covered area of a grid face. Integrating the axial distance over
//! clipped patches gives the material volume in a cell. Both integrals are
//! polygon moments of the original triangles, independent of a sample grid.

use crate::cut_geometry::default_minimum_fluid_fraction;
use crate::stl::{cross, oriented_cut_surface, sub, CutSurface, Facet, Point};
use crate::{CutGeometry, FlowCase, Geometry};
use serde::Serialize;

const FRACTION_TOLERANCE: f64 = 2e-9;
const ROUND_OFF: f64 = 2e-12;

#[derive(Debug, Serialize)]
pub struct StlCutGeometry {
    pub geometry: Geometry,
    pub cut_geometry: CutGeometry,
    pub diagnostics: StlCutDiagnostics,
}

#[derive(Debug, Serialize)]
pub struct StlCutDiagnostics {
    pub grid_cells: [usize; 3],
    pub source_fnv1a64: String,
    pub scale_to_m: f32,
    pub bounds_m: [Point; 2],
    pub triangle_count: usize,
    pub shell_count: usize,
    pub stl_solid_volume_m3: f64,
    pub integrated_solid_volume_m3: f64,
    pub partially_open_cells: usize,
    /// Several material boundaries inside the same cell. The single-pressure
    /// MAC topology cannot certify that all its fluid openings communicate.
    pub multiple_wall_patch_cells: Vec<[usize; 3]>,
    /// Material exists inside the cell but leaves all six Cartesian faces open.
    pub hidden_wall_cells: Vec<[usize; 3]>,
}

struct Grid {
    edges: [Vec<f64>; 3],
    dims: [usize; 3],
    stride: [usize; 3],
    count: usize,
}

impl Grid {
    fn new(edges: &[Vec<f32>; 3]) -> Result<Self, String> {
        if edges.iter().any(|axis| {
            axis.len() < 2
                || axis.iter().any(|x| !x.is_finite())
                || axis.windows(2).any(|x| x[0] >= x[1])
        }) {
            return Err(
                "STL cut geometry requires three finite, strictly increasing edge arrays".into(),
            );
        }
        let dims = edges.each_ref().map(|axis| axis.len() - 1);
        let count = dims
            .into_iter()
            .try_fold(1usize, |n, size| n.checked_mul(size))
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or("STL cut lattice exceeds the supported cell index range")?;
        Ok(Self {
            edges: edges
                .each_ref()
                .map(|axis| axis.iter().copied().map(f64::from).collect()),
            dims,
            stride: [1, dims[0], dims[0] * dims[1]],
            count,
        })
    }

    fn cell(&self, index: usize) -> [usize; 3] {
        std::array::from_fn(|d| index / self.stride[d] % self.dims[d])
    }

    fn limits(&self, cell: [usize; 3]) -> [Point; 2] {
        [0, 1].map(|end| std::array::from_fn(|d| self.edges[d][cell[d] + end]))
    }
}

#[derive(Clone, Copy)]
struct Polygon {
    points: [Point; 10],
    len: usize,
}

impl Polygon {
    fn triangle(facet: Facet) -> Self {
        let mut points = [[0.; 3]; 10];
        points[..3].copy_from_slice(&facet);
        Self { points, len: 3 }
    }

    fn points(&self) -> &[Point] {
        &self.points[..self.len]
    }

    fn push(&mut self, p: Point) {
        if self.points().last() != Some(&p) {
            self.points[self.len] = p;
            self.len += 1;
        }
    }

    fn clip(self, axis: usize, position: f64, keep_above: bool) -> Self {
        let mut out = Self {
            points: [[0.; 3]; 10],
            len: 0,
        };
        let Some(&last) = self.points().last() else {
            return out;
        };
        let inside = |p: Point| {
            if keep_above {
                p[axis] >= position
            } else {
                p[axis] <= position
            }
        };
        let mut previous = last;
        for &current in self.points() {
            if inside(previous) != inside(current) {
                // Canonical ordering gives the same point from either triangle
                // that shares this edge. Keep the clipped coordinate exact.
                let (low, high) = if previous[axis] < current[axis] {
                    (previous, current)
                } else {
                    (current, previous)
                };
                let mut intersection = if position == low[axis] {
                    low
                } else if position == high[axis] {
                    high
                } else {
                    let t = (position - low[axis]) / (high[axis] - low[axis]);
                    std::array::from_fn(|d| low[d] + t * (high[d] - low[d]))
                };
                intersection[axis] = position;
                out.push(intersection);
            }
            if inside(current) {
                out.push(current);
            }
            previous = current;
        }
        if out.len > 1 && out.points[0] == out.points[out.len - 1] {
            out.len -= 1;
        }
        out
    }

    fn clip_strip(self, axis: usize, lo: f64, hi: f64) -> Self {
        self.clip(axis, lo, true).clip(axis, hi, false)
    }

    fn range(&self, axis: usize) -> [f64; 2] {
        self.points()
            .iter()
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], p| {
                [lo.min(p[axis]), hi.max(p[axis])]
            })
    }

    fn projected_integral(&self, axis: usize, origin: f64) -> [f64; 2] {
        if self.len < 3 {
            return [0.; 2];
        }
        let p = self.points[0];
        let mut area = 0.;
        let mut axial_moment = 0.;
        for triangle in self.points()[1..].windows(2) {
            let [a, b] = [triangle[0], triangle[1]];
            let piece = 0.5 * cross(sub(a, p), sub(b, p))[axis];
            area += piece;
            axial_moment +=
                piece * ((p[axis] - origin) + (a[axis] - origin) + (b[axis] - origin)) / 3.;
        }
        [area, axial_moment]
    }

    fn tangential_moment(&self, axis: usize, center: [f64; 2]) -> [f64; 2] {
        if self.len < 3 {
            return [0.; 2];
        }
        let [_, u, v] = axis_order(axis);
        let mut moment = [0.; 2];
        let p = self.points[0];
        for pair in self.points()[1..].windows(2) {
            let area = 0.5 * cross(sub(pair[0], p), sub(pair[1], p))[axis];
            for (i, coord) in [u, v].into_iter().enumerate() {
                moment[i] +=
                    area * (p[coord] + pair[0][coord] + pair[1][coord] - 3. * center[i]) / 3.;
            }
        }
        moment
    }
}

fn cell_range(edges: &[f64], [lo, hi]: [f64; 2]) -> std::ops::Range<usize> {
    let start = edges.partition_point(|x| *x <= lo).saturating_sub(1);
    let end = edges.partition_point(|x| *x < hi).min(edges.len() - 1);
    start..end
}

fn fraction(value: f64, element: impl FnOnce() -> String) -> Result<f64, String> {
    if !(-FRACTION_TOLERANCE..=1. + FRACTION_TOLERANCE).contains(&value) {
        return Err(format!(
            "invalid STL cut fraction {value} at {}; check for intersecting shells or degenerate geometry",
            element()
        ));
    }
    Ok(if value < ROUND_OFF {
        0.
    } else if value > 1. - ROUND_OFF {
        1.
    } else {
        value
    })
}

#[derive(Clone, Copy, Default)]
struct FaceIntegral {
    full_delta: f64,
    clipped: f64,
    coplanar_solid: f64,
}

#[derive(Clone, Copy, Default)]
struct FaceMoment {
    delta: [f64; 2],
    clipped: [f64; 2],
    coplanar: [f64; 2],
}

fn integrate_faces(
    edges: &[f64],
    axis: usize,
    polygon: Polygon,
    [lo, hi]: [f64; 2],
    area: f64,
    faces: &mut [FaceIntegral],
    moments: Option<(&mut [FaceMoment], [f64; 2])>,
) {
    // The right-hand trace excludes coplanar triangles. For an outward
    // triangle pointing along +axis the material is on the left, so the
    // opening on the shared face must exclude that patch too.
    let coplanar = lo == hi;
    let full_faces = edges.partition_point(|e| *e < lo || (!coplanar && *e == lo));
    faces[0].full_delta += area;
    if let Some(stop) = faces.get_mut(full_faces) {
        stop.full_delta -= area;
    }
    let mut moments = moments;
    if let Some((out, center)) = moments.as_mut() {
        let m = polygon.tangential_moment(axis, *center);
        for (d, value) in m.into_iter().enumerate() {
            out[0].delta[d] += value;
            if let Some(stop) = out.get_mut(full_faces) {
                stop.delta[d] -= value;
            }
            if coplanar && area > 0. && edges.get(full_faces) == Some(&lo) {
                out[full_faces].coplanar[d] += value;
            }
        }
    }
    if coplanar {
        if area > 0. && edges.get(full_faces) == Some(&lo) {
            faces[full_faces].coplanar_solid += area;
        }
    } else {
        for (i, &position) in edges
            .iter()
            .enumerate()
            .skip(full_faces)
            .take_while(|(_, x)| **x < hi)
        {
            let patch = polygon.clip(axis, position, true);
            faces[i].clipped += patch.projected_integral(axis, position)[0];
            if let Some((out, center)) = moments.as_mut() {
                let m = patch.tangential_moment(axis, *center);
                for (sum, value) in out[i].clipped.iter_mut().zip(m) {
                    *sum += value;
                }
            }
        }
    }
}

pub(super) struct Apertures {
    axis: usize,
    dims: [usize; 3],
    fractions: Vec<f64>,
    centers: Option<Vec<[f64; 2]>>,
}

impl Apertures {
    fn index(&self, position: [usize; 3]) -> usize {
        let [d, u, v] = axis_order(self.axis);
        position[d] + (self.dims[d] + 1) * (position[u] + self.dims[u] * position[v])
    }

    pub(super) fn get(&self, position: [usize; 3]) -> f64 {
        self.fractions[self.index(position)]
    }

    pub(super) fn center(&self, position: [usize; 3]) -> [f64; 2] {
        self.centers.as_ref().expect("aperture moments requested")[self.index(position)]
    }
}

fn axis_order(axis: usize) -> [usize; 3] {
    [axis, (axis + 1) % 3, (axis + 2) % 3]
}

fn projection(
    grid: &Grid,
    mesh: &CutSurface,
    axis: usize,
    solid_fraction: Option<&mut [f64]>,
    wall_facets: &mut Vec<(usize, usize)>,
    centroids: bool,
) -> Result<Apertures, String> {
    let [d, u, v] = axis_order(axis);
    let [nd, nu, nv] = [d, u, v].map(|i| grid.dims[i]);
    let [ed, eu, ev] = [d, u, v].map(|i| grid.edges[i].as_slice());
    let [sd, su, sv] = [d, u, v].map(|i| grid.stride[i]);
    let mut faces = vec![FaceIntegral::default(); (nd + 1) * nu * nv];
    let mut moments = solid_fraction.as_ref().map(|_| vec![0.; grid.count]);
    let mut face_moments = centroids.then(|| vec![FaceMoment::default(); faces.len()]);
    for (facet_id, &triangle) in mesh.facets.iter().enumerate() {
        let normal = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
        if normal[d] == 0. {
            continue;
        }
        // Collect wall patches once, along the triangle's largest projection.
        let main_axis = (0..3)
            .max_by(|&i, &j| normal[i].abs().total_cmp(&normal[j].abs()))
            .unwrap();
        let polygon = Polygon::triangle(triangle);
        for k in cell_range(ev, polygon.range(v)) {
            let strip = polygon.clip_strip(v, ev[k], ev[k + 1]);
            for j in cell_range(eu, strip.range(u)) {
                let column = strip.clip_strip(u, eu[j], eu[j + 1]);
                let area = column.projected_integral(d, 0.)[0];
                if area == 0. {
                    continue;
                }
                let range @ [lo, hi] = column.range(d);
                let offset = (k * nu + j) * (nd + 1);
                integrate_faces(
                    ed,
                    d,
                    column,
                    range,
                    area,
                    &mut faces[offset..offset + nd + 1],
                    face_moments.as_mut().map(|values| {
                        (
                            &mut values[offset..offset + nd + 1],
                            [0.5 * (eu[j] + eu[j + 1]), 0.5 * (ev[k] + ev[k + 1])],
                        )
                    }),
                );
                if moments.is_none() && d != main_axis {
                    continue;
                }
                // Assign a coplanar patch to the slab ending on its plane.
                // Its moment accounts for the jump missing in the right trace.
                let cells = if lo == hi {
                    let i = ed.partition_point(|x| *x < lo);
                    i.saturating_sub(1)..i
                } else {
                    cell_range(ed, range)
                };
                for i in cells {
                    let patch = column.clip_strip(d, ed[i], ed[i + 1]);
                    let [patch_area, moment] = patch.projected_integral(d, ed[i]);
                    let index = i * sd + j * su + k * sv;
                    if let Some(moments) = &mut moments {
                        moments[index] += moment;
                    }
                    let [patch_lo, patch_hi] = patch.range(d);
                    // A patch lying on an exterior face of this cell is dealt
                    // with by the shared aperture, rather than as a wall inside.
                    if d == main_axis
                        && patch_area != 0.
                        && !(patch_lo == patch_hi && (patch_lo == ed[i] || patch_hi == ed[i + 1]))
                    {
                        wall_facets.push((index, facet_id));
                    }
                }
            }
        }
    }
    let mut openings = Vec::with_capacity(faces.len());
    let mut centers = centroids.then(|| Vec::with_capacity(faces.len()));
    let mut solid_fraction = solid_fraction;
    for k in 0..nv {
        for j in 0..nu {
            let area = (eu[j + 1] - eu[j]) * (ev[k + 1] - ev[k]);
            let offset = (k * nu + j) * (nd + 1);
            let mut full_area = 0.;
            let mut full_moment = [0.; 2];
            for (i, entry) in faces[offset..offset + nd + 1].iter().enumerate() {
                full_area += entry.full_delta;
                let right_area = full_area + entry.clipped;
                let open = fraction(1. - (right_area + entry.coplanar_solid) / area, || {
                    format!("axis-{d} face at ({i}, {j}, {k})")
                })?;
                openings.push(open);
                if let (Some(m), Some(centers)) = (&face_moments, &mut centers) {
                    let m = m[offset + i];
                    let span = [[eu[j], eu[j + 1]], [ev[k], ev[k + 1]]];
                    let center = std::array::from_fn(|t| {
                        full_moment[t] += m.delta[t];
                        let [lo, hi] = span[t];
                        let mid = 0.5 * (lo + hi);
                        if open > 0. && open < 1. {
                            mid - (full_moment[t] + m.clipped[t] + m.coplanar[t]) / (open * area)
                        } else {
                            mid
                        }
                    });
                    if center
                        .into_iter()
                        .zip(span)
                        .any(|(c, [lo, hi])| !c.is_finite() || c < lo - 1e-7 || c > hi + 1e-7)
                    {
                        return Err(format!(
                            "aperture centroid outside axis-{d} panel at ({i}, {j}, {k})"
                        ));
                    }
                    centers.push(center);
                }
                if i > 0 {
                    if let (Some(solid), Some(moments)) = (&mut solid_fraction, &moments) {
                        let index = (i - 1) * sd + j * su + k * sv;
                        let width = ed[i] - ed[i - 1];
                        solid[index] =
                            fraction((right_area + moments[index] / width) / area, || {
                                format!("cell {:?}", grid.cell(index))
                            })?;
                    }
                }
            }
        }
    }
    Ok(Apertures {
        axis,
        dims: grid.dims,
        fractions: openings,
        centers,
    })
}

fn edge_crosses_interior(a: Point, b: Point, [lo, hi]: [Point; 2]) -> bool {
    let (mut start, mut end) = (0f64, 1f64);
    for d in 0..3 {
        let delta = b[d] - a[d];
        if delta == 0. {
            if !(lo[d] < a[d] && a[d] < hi[d]) {
                return false;
            }
        } else {
            let p = (lo[d] - a[d]) / delta;
            let q = (hi[d] - a[d]) / delta;
            start = start.max(p.min(q));
            end = end.min(p.max(q));
        }
    }
    start < end
}

fn multiple_wall_patches(
    grid: &Grid,
    mesh: &CutSurface,
    walls: &mut [(usize, usize)],
    volume: &[f32],
) -> Vec<[usize; 3]> {
    walls.sort_unstable();
    let mut ambiguous = Vec::new();
    let mut seen = Vec::new();
    let mut todo = Vec::new();
    for group in walls.chunk_by(|a, b| a.0 == b.0) {
        let cell = group[0].0;
        if group.len() < 2 || volume[cell] == 0. || volume[cell] == 1. {
            continue;
        }
        let coordinates = grid.cell(cell);
        let limits = grid.limits(coordinates);
        seen.clear();
        seen.resize(group.len(), false);
        seen[0] = true;
        todo.push(group[0].1);
        let mut reached = 0;
        while let Some(facet) = todo.pop() {
            reached += 1;
            for (edge, &next) in mesh.neighbors[facet].iter().enumerate() {
                let Ok(slot) = group.binary_search_by_key(&next, |pair| pair.1) else {
                    continue;
                };
                let triangle = mesh.facets[facet];
                if !seen[slot]
                    && edge_crosses_interior(triangle[edge], triangle[(edge + 1) % 3], limits)
                {
                    seen[slot] = true;
                    todo.push(next);
                }
            }
        }
        if reached != group.len() {
            ambiguous.push(coordinates);
        }
    }
    ambiguous
}

fn solid_runs(volume: &[f32]) -> Vec<[u32; 2]> {
    let mut runs: Vec<[u32; 2]> = Vec::new();
    for (index, &fraction) in volume.iter().enumerate() {
        if fraction == 0. {
            let index = index as u32;
            if let Some(run) = runs.last_mut().filter(|r| r[0] + r[1] == index) {
                run[1] += 1;
            } else {
                runs.push([index, 1]);
            }
        }
    }
    runs
}

/// @entry Clip a closed triangle mesh against the supplied physical grid.
/// Positive internal faces are owned by the negative cell. The physical x
/// planes supply the two port apertures. The solver sets its outer y/z walls.
pub fn clip_stl(
    bytes: &[u8],
    scale_to_m: f32,
    cell_edges_m: &[Vec<f32>; 3],
) -> Result<StlCutGeometry, String> {
    let mesh = oriented_cut_surface(bytes, scale_to_m)?;
    clip_surface(&mesh, bytes, scale_to_m, cell_edges_m).map(|(geometry, _)| geometry)
}

pub(super) fn clip_surface(
    mesh: &CutSurface,
    bytes: &[u8],
    scale_to_m: f32,
    cell_edges_m: &[Vec<f32>; 3],
) -> Result<(StlCutGeometry, [Apertures; 3]), String> {
    clip_cut_lattice(mesh, bytes, scale_to_m, cell_edges_m, false)
}

pub(super) fn clip_cut_lattice(
    mesh: &CutSurface,
    bytes: &[u8],
    scale_to_m: f32,
    cell_edges_m: &[Vec<f32>; 3],
    planar: bool,
) -> Result<(StlCutGeometry, [Apertures; 3]), String> {
    let grid = Grid::new(cell_edges_m)?;
    for (d, edge) in grid.edges.iter().enumerate() {
        if mesh.bounds_m[0][d] < edge[0] || mesh.bounds_m[1][d] > edge[edge.len() - 1] {
            return Err(format!(
                "scaled STL lies outside the supplied grid on axis {d}"
            ));
        }
    }
    let mut solid = vec![0.; grid.count];
    let mut walls = Vec::new();
    let apertures = [
        projection(&grid, mesh, 0, Some(&mut solid), &mut walls, planar)?,
        projection(&grid, mesh, 1, None, &mut walls, planar)?,
        projection(&grid, mesh, 2, None, &mut walls, false)?,
    ];
    let integrated_volume: f64 = solid
        .iter()
        .enumerate()
        .map(|(i, &fraction)| {
            let [lo, hi] = grid.limits(grid.cell(i));
            fraction * (0..3).map(|d| hi[d] - lo[d]).product::<f64>()
        })
        .sum();
    if !mesh.facets.is_empty()
        && (integrated_volume <= 0. || (integrated_volume / mesh.volume_m3 - 1.).abs() > 1e-6)
    {
        return Err(format!("integrated solid volume {integrated_volume:e} m³ differs from the closed STL volume {:e} m³",mesh.volume_m3));
    }
    let volume: Vec<f32> = solid.into_iter().map(|solid| (1. - solid) as f32).collect();
    let ambiguous = multiple_wall_patches(&grid, mesh, &mut walls, &volume);
    let mut hidden = Vec::new();
    let mut cut_geometry = CutGeometry {
        minimum_fluid_fraction: default_minimum_fluid_fraction(),
        fluid_volume_fractions: Vec::new(),
        positive_face_open_fractions: Vec::new(),
        inlet_face_open_fractions: Vec::new(),
    };
    for (index, &fluid) in volume.iter().enumerate() {
        let cell = grid.cell(index);
        if fluid > 0. && fluid < 1. {
            cut_geometry.fluid_volume_fractions.push((index, fluid));
            let active_axes = if planar { 2 } else { 3 };
            if apertures.iter().take(active_axes).enumerate().all(|(d, face)| {
                let mut high = cell;
                high[d] += 1;
                face.get(cell) == 1. && face.get(high) == 1.
            }) {
                hidden.push(cell);
            }
        }
        if cell[0] == 0 {
            let opening = apertures[0].get(cell);
            if opening > FRACTION_TOLERANCE && fluid == 0. {
                return Err(format!(
                    "STL cut inlet has a positive opening into solid cell {cell:?}"
                ));
            }
            if fluid > 0. && (opening as f32) < 1. {
                cut_geometry
                    .inlet_face_open_fractions
                    .push((index / grid.dims[0], opening as f32));
            }
        }
        for (d, face) in apertures.iter().enumerate() {
            let mut high = cell;
            high[d] += 1;
            if d != 0 && high[d] == grid.dims[d] {
                continue;
            }
            let neighbor_open = high[d] == grid.dims[d] || volume[index + grid.stride[d]] > 0.;
            let opening = face.get(high);
            if fluid > 0. && neighbor_open {
                if (opening as f32) < 1. {
                    cut_geometry.positive_face_open_fractions.push((
                        index,
                        d as u8,
                        opening as f32,
                    ));
                }
            } else if opening > FRACTION_TOLERANCE {
                return Err(format!(
                    "STL cut face on axis {d} has a positive opening into a solid at {cell:?}"
                ));
            }
        }
    }
    let result = StlCutGeometry {
        geometry: Geometry::VoxelBody {
            solid_runs: solid_runs(&volume),
        },
        diagnostics: StlCutDiagnostics {
            grid_cells: grid.dims,
            source_fnv1a64: crate::case::mask_fingerprint(bytes.iter().copied()),
            scale_to_m,
            bounds_m: mesh.bounds_m,
            triangle_count: mesh.facets.len(),
            shell_count: mesh.shell_count,
            stl_solid_volume_m3: mesh.volume_m3,
            integrated_solid_volume_m3: integrated_volume,
            partially_open_cells: cut_geometry.fluid_volume_fractions.len(),
            multiple_wall_patch_cells: ambiguous,
            hidden_wall_cells: hidden,
        },
        cut_geometry,
    };
    Ok((result, apertures))
}

/// @entry Add a closed STL obstacle to a validated axial duct. Existing whole
/// solid cells (including the periodic span seal) remain solid.
pub fn cut_stl_case(bytes: &[u8], scale_to_m: f32, mut case: FlowCase) -> Result<FlowCase, String> {
    case.validate()?;
    if !case.uses_axial_duct() {
        return Err("STL cut case requires an axial duct template; use the geometry export for a wind-tunnel grid".into());
    }
    if case.cut_geometry.is_some() {
        return Err(
            "STL cut case requires a whole-cell axial duct template before adding the STL".into(),
        );
    }
    let edges = case.cell_edges_m.as_ref().unwrap();
    let raster = clip_stl(bytes, scale_to_m, edges)?;
    let [nx, ny, nz] = raster.diagnostics.grid_cells;
    let plane = nx * ny;
    let dims = [nx, ny, nz];
    let [lo, hi] = raster.diagnostics.bounds_m;
    if lo[0] <= f64::from(edges[0][0]) || hi[0] >= f64::from(edges[0][nx]) {
        return Err("the STL obstacle must leave the axial duct ports unchanged".into());
    }
    if lo[2] < f64::from(edges[2][1]) || hi[2] > f64::from(edges[2][nz - 1]) {
        return Err("the STL obstacle extends into the axial duct's sealed span layers".into());
    }
    let mut volume: Vec<_> = case
        .volume_mask()
        .into_iter()
        .map(|v| if v == 0 { 1. } else { 0. })
        .collect();
    let mut combined = raster.cut_geometry;
    let Geometry::VoxelBody {
        solid_runs: stl_solid,
    } = raster.geometry
    else {
        unreachable!("STL cut geometry uses voxel runs for fully solid cells");
    };
    for [begin, count] in stl_solid {
        volume[begin as usize..(begin + count) as usize].fill(0.);
    }
    for (&[x, y, z], reason) in raster
        .diagnostics
        .multiple_wall_patch_cells
        .iter()
        .map(|c| (c, "separate wall patches"))
        .chain(
            raster
                .diagnostics
                .hidden_wall_cells
                .iter()
                .map(|c| (c, "wall with no cut grid face")),
        )
    {
        if volume[x + nx * (y + ny * z)] > 0. {
            return Err(format!("unresolved STL wall at cell {x},{y},{z}: {reason}; refine that region before solving"));
        }
    }
    combined
        .fluid_volume_fractions
        .retain(|&(index, _)| volume[index] > 0.);
    combined
        .positive_face_open_fractions
        .retain(|&(index, axis, _)| {
            if volume[index] == 0. {
                return false;
            }
            let d = axis as usize;
            let stride = [1, nx, plane][d];
            index / stride % dims[d] + 1 == dims[d] || volume[index + stride] > 0.
        });
    combined
        .inlet_face_open_fractions
        .retain(|&(row, _)| volume[row * nx] > 0.);
    case.geometry = Geometry::VoxelBody {
        solid_runs: solid_runs(&volume),
    };
    case.cut_geometry = Some(combined);
    case.source_mesh = None;
    case.validate()?;
    Ok(case)
}

/// @entry Provide the same clipped geometry to non-Rust callers.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn stl_cut_geometry_json(
    bytes: &[u8],
    scale_to_m: f32,
    cell_edges_json: &str,
) -> Result<String, String> {
    let edges = serde_json::from_str(cell_edges_json)
        .map_err(|e| format!("invalid cell edge arrays: {e}"))?;
    serde_json::to_string(&clip_stl(bytes, scale_to_m, &edges)?).map_err(|e| e.to_string())
}

/// @entry Build a solver-ready axial duct case in native code or WebAssembly.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn stl_cut_case_json(
    bytes: &[u8],
    scale_to_m: f32,
    settings_json: &str,
) -> Result<String, String> {
    let case =
        serde_json::from_str(settings_json).map_err(|e| format!("invalid duct template: {e}"))?;
    serde_json::to_string(&cut_stl_case(bytes, scale_to_m, case)?).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary_stl(facets: &[Facet]) -> Vec<u8> {
        let mut bytes = vec![0; 80];
        bytes.extend((facets.len() as u32).to_le_bytes());
        for triangle in facets {
            bytes.extend([0; 12]);
            for &value in triangle.iter().flatten() {
                bytes.extend((value as f32).to_le_bytes());
            }
            bytes.extend([0; 2]);
        }
        bytes
    }

    fn block([x, y, z]: Point, [a, b, c]: Point) -> Vec<Facet> {
        let p = [
            [x, y, z],
            [a, y, z],
            [a, b, z],
            [x, b, z],
            [x, y, c],
            [a, y, c],
            [a, b, c],
            [x, b, c],
        ];
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
        ]
        .into_iter()
        .flat_map(|[i, j, k, l]| [[p[i], p[j], p[k]], [p[i], p[k], p[l]]])
        .collect()
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-7, "{actual} vs {expected}");
    }

    #[test]
    fn oblique_cut_has_analytic_volume_and_three_shared_apertures() {
        let origin = [0.; 3];
        let [x, y, z] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let stl = binary_stl(&[[origin, z, y], [origin, x, z], [origin, y, x], [x, y, z]]);
        let edges = [
            vec![0., 0.5, 1.25],
            vec![0., 0.375, 1.25],
            vec![0., 0.375, 1.25],
        ];
        let r = clip_stl(&stl, 1., &edges).unwrap();
        close(r.diagnostics.integrated_solid_volume_m3, 1. / 6.);
        let fractions = &r.cut_geometry.fluid_volume_fractions;
        close(
            f64::from(fractions.iter().find(|pair| pair.0 == 0).unwrap().1),
            1. / 27.,
        );
        let faces = &r.cut_geometry.positive_face_open_fractions;
        for (d, expected) in [(0, 2. / 9.), (1, 1. / 6.), (2, 1. / 6.)] {
            let face = faces
                .iter()
                .find(|&(cell, axis, _)| *cell == 0 && *axis == d)
                .unwrap();
            close(f64::from(face.2), expected);
        }
        assert!(r.diagnostics.multiple_wall_patch_cells.is_empty());
    }

    #[test]
    fn triangular_aperture_preserves_the_mean_of_a_linear_velocity() {
        let origin = [0.; 3];
        let [x, y, z] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let stl = binary_stl(&[[origin, z, y], [origin, x, z], [origin, y, x], [x, y, z]]);
        let mesh = oriented_cut_surface(&stl, 1.).unwrap();
        let edges = [
            vec![0., 0.5, 1.25],
            vec![0., 0.375, 1.25],
            vec![0., 0.375, 1.25],
        ];
        let (_, a) = momentum_geometry_all(&mesh, &edges, true).unwrap();
        let face = [1, 0, 0];
        close(a[0].get(face), 2. / 9.);
        let [u, v] = a[0].center(face);
        close(u, 7. / 24.);
        close(v, 7. / 24.);
        let velocity = |u, v| 2. + 3. * u - 7. * v;
        let mean = (velocity(0.125, 0.375) + velocity(0.375, 0.125) + velocity(0.375, 0.375)) / 3.;
        close(velocity(u, v), mean);
    }

    #[test]
    fn coplanar_material_blocks_a_face_even_with_fluid_on_its_positive_side() {
        let mut facets = block([0.125, 0.25, 0.25], [0.5, 0.75, 0.75]);
        let edges = [vec![0., 0.5, 1.25], vec![0., 1.], vec![0., 1.]];
        let a = clip_stl(&binary_stl(&facets), 1., &edges).unwrap();
        close(a.diagnostics.integrated_solid_volume_m3, 0.09375);
        assert_eq!(
            a.cut_geometry.positive_face_open_fractions,
            vec![(0, 0, 0.75)]
        );
        assert_eq!(a.cut_geometry.fluid_volume_fractions, vec![(0, 0.8125)]);
        for triangle in &mut facets {
            triangle.swap(1, 2);
        }
        let b = clip_stl(&binary_stl(&facets), 1., &edges).unwrap();
        assert_eq!(a.cut_geometry, b.cut_geometry);
    }

    #[test]
    fn inner_shell_cuts_out_a_cavity_and_open_stl_is_rejected() {
        let mut facets = block([0.125; 3], [0.875; 3]);
        facets.extend(block([0.25; 3], [0.75; 3]));
        let edges = std::array::from_fn(|_| vec![0., 0.375, 0.625, 1.]);
        let r = clip_stl(&binary_stl(&facets), 1., &edges).unwrap();
        close(
            r.diagnostics.integrated_solid_volume_m3,
            0.75f64.powi(3) - 0.5f64.powi(3),
        );
        assert_eq!(r.diagnostics.shell_count, 2);
        facets.pop();
        let error = clip_stl(&binary_stl(&facets), 1., &edges).unwrap_err();
        assert!(error.contains("open STL boundary"), "{error}");
    }

    #[test]
    fn detects_two_wall_sides_inside_one_cell_and_an_entirely_hidden_wall() {
        let edges = std::array::from_fn(|_| vec![0., 1.]);
        let plate = block([0.375, 0., 0.], [0.625, 1., 1.]);
        let r = clip_stl(&binary_stl(&plate), 1., &edges).unwrap();
        assert_eq!(r.diagnostics.multiple_wall_patch_cells, vec![[0, 0, 0]]);
        let hidden = block([0.25; 3], [0.75; 3]);
        let r = clip_stl(&binary_stl(&hidden), 1., &edges).unwrap();
        assert_eq!(r.diagnostics.hidden_wall_cells, vec![[0, 0, 0]]);
    }
}

/// Integrate the fluid half-box volumes, all shared apertures and the tangential
/// no-slip wall area for one staggered velocity component.
pub(super) fn momentum_geometry(
    mesh: &CutSurface,
    edges: &[Vec<f32>; 3],
    component: usize,
    centroids: bool,
) -> Result<(Vec<[f64; 2]>, [Apertures; 3]), String> {
    let (measures, apertures) = momentum_geometry_all(mesh, edges, centroids)?;
    Ok((
        measures
            .into_iter()
            .map(|measure| [measure[0], measure[component + 1]])
            .collect(),
        apertures,
    ))
}

/// Integrate the same staggered control-volume geometry for all three normal
/// components in one pass over the surface.
pub(super) fn momentum_geometry_all(
    mesh: &CutSurface,
    edges: &[Vec<f32>; 3],
    centroids: bool,
) -> Result<(Vec<[f64; 4]>, [Apertures; 3]), String> {
    let grid = Grid::new(edges)?;
    let mut solid = vec![0.; grid.count];
    let mut walls = Vec::new();
    let apertures = [
        projection(&grid, mesh, 0, Some(&mut solid), &mut walls, centroids)?,
        projection(&grid, mesh, 1, None, &mut walls, centroids)?,
        projection(&grid, mesh, 2, None, &mut walls, centroids)?,
    ];
    let mut measures: Vec<_> = solid
        .into_iter()
        .enumerate()
        .map(|(i, fraction)| {
            let [lo, hi] = grid.limits(grid.cell(i));
            [
                (1. - fraction) * (0..3).map(|d| hi[d] - lo[d]).product::<f64>(),
                0.,
                0.,
                0.,
            ]
        })
        .collect();
    // Include coplanar walls here as well as nonaligned patches. An aligned
    // surface contributes only to the cell on the fluid (outward) side.
    for &facet in &mesh.facets {
        let normal = cross(sub(facet[1], facet[0]), sub(facet[2], facet[0]));
        let length = normal.iter().map(|n| n * n).sum::<f64>().sqrt();
        let normal = normal.map(|n| n / length);
        let tangential: [f64; 3] = std::array::from_fn(|d| (1. - normal[d].powi(2)).max(0.));
        if tangential.iter().all(|&value| value == 0.) {
            continue;
        }
        let axis = (0..3)
            .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
            .unwrap();
        let triangle = Polygon::triangle(facet);
        let ranges: [_; 3] = std::array::from_fn(|d| {
            let bounds @ [lo, hi] = triangle.range(d);
            let edge = &grid.edges[d];
            if lo == hi {
                if let Ok(i) = edge.binary_search_by(|x| x.total_cmp(&lo)) {
                    let j = if normal[d] > 0. {
                        Some(i)
                    } else {
                        i.checked_sub(1)
                    };
                    return j.filter(|&j| j < grid.dims[d]).map_or(0..0, |j| j..j + 1);
                }
            }
            cell_range(edge, bounds)
        });
        for z in ranges[2].clone() {
            for y in ranges[1].clone() {
                for x in ranges[0].clone() {
                    let q = [x, y, z];
                    let i = x + grid.stride[1] * y + grid.stride[2] * z;
                    if measures[i][0] == 0. {
                        continue;
                    }
                    let [lo, hi] = grid.limits(q);
                    let patch = (0..3).fold(triangle, |p, d| p.clip_strip(d, lo[d], hi[d]));
                    let area = patch.projected_integral(axis, 0.)[0].abs() / normal[axis].abs();
                    // Accumulate the wall area seen by this staggered control
                    // volume. Its distance is derived after the two halves have
                    // been assembled, so a cut patch is not measured from the
                    // nearest half-cell midpoint.
                    for (measure, weight) in measures[i][1..].iter_mut().zip(tangential) {
                        *measure += area * weight;
                    }
                }
            }
        }
    }
    Ok((measures, apertures))
}
