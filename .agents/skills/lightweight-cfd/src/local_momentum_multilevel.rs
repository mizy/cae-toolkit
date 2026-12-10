//! Cut-face momentum on nonconforming Cartesian leaves.
//!
//! The pressure mesh already owns every open fine subface at a coarse/fine
//! interface. This module builds the staggered momentum control volumes from
//! the real leaf bounds, splits each tangent face where the adjacent leaves
//! disagree, and leaves the pressure projection unchanged.
use super::{pack, Edge, Geometry, EXTERIOR};
use crate::local_mesh::{LocalMacCase, LocalMesh};
use crate::stl::CutSurface;
use crate::stl_cut::{momentum_geometry_all, Apertures};
use crate::TunnelWall;
use std::ops::Range;

fn midpoint(lo: f32, hi: f32) -> f32 {
    lo + 0.5 * (hi - lo)
}

#[derive(Clone, Copy)]
struct Bounds {
    lo: [f32; 3],
    hi: [f32; 3],
}

impl Bounds {
    fn width(self, axis: usize) -> f64 {
        f64::from(self.hi[axis]) - f64::from(self.lo[axis])
    }

    fn center_axis(self, axis: usize) -> f64 {
        0.5 * (f64::from(self.lo[axis]) + f64::from(self.hi[axis]))
    }

    fn area(self, normal: usize) -> f64 {
        let [u, v] = other_axes(normal);
        self.width(u) * self.width(v)
    }

    fn contains(self, point: [f64; 3], axes: [usize; 2]) -> bool {
        axes.into_iter().all(|axis| {
            let lo = f64::from(self.lo[axis]);
            let hi = f64::from(self.hi[axis]);
            point[axis] >= lo && point[axis] <= hi
        })
    }
}

fn other_axes(axis: usize) -> [usize; 2] {
    [(axis + 1) % 3, (axis + 2) % 3]
}

struct OctantGrid {
    edges: [Vec<f32>; 3],
    stride: [usize; 3],
}

impl OctantGrid {
    fn from_leaves(mesh: &LocalMesh) -> Result<Self, String> {
        let mut values: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
        for leaf in &mesh.leaves {
            for (axis, edges) in values.iter_mut().enumerate() {
                let [lo, hi] = leaf.bounds_m.map(|corner| corner[axis]);
                let center = midpoint(lo, hi);
                if !(lo < center && center < hi) {
                    return Err("cut-face momentum leaf has no distinct FP32 midpoint".into());
                }
                edges.extend([lo, center, hi]);
            }
        }
        for edges in &mut values {
            edges.sort_by(f32::total_cmp);
            edges.dedup_by(|a, b| *a == *b);
        }
        let dims = values.each_ref().map(|edges| edges.len() - 1);
        Ok(Self {
            edges: values,
            stride: [1, dims[0], dims[0] * dims[1]],
        })
    }

    fn index(&self, q: [usize; 3]) -> usize {
        q[0] + self.stride[1] * q[1] + self.stride[2] * q[2]
    }

    fn axis_index(&self, axis: usize, value: f32) -> usize {
        self.edges[axis]
            .binary_search_by(|candidate| candidate.partial_cmp(&value).unwrap())
            .expect("leaf boundary is present in the octant lattice")
    }

    fn ranges(&self, [lo, hi]: [[f32; 3]; 2]) -> [Range<usize>; 3] {
        std::array::from_fn(|axis| self.axis_index(axis, lo[axis])..self.axis_index(axis, hi[axis]))
    }

    fn open_area(&self, apertures: &[Apertures; 3], face: Bounds, axis: usize) -> f64 {
        let [u, v] = other_axes(axis);
        if face.lo[u] >= face.hi[u] || face.lo[v] >= face.hi[v] {
            return 0.;
        }
        let range = |d| self.axis_index(d, face.lo[d])..self.axis_index(d, face.hi[d]);
        let mut q = [0; 3];
        q[axis] = self.axis_index(axis, face.lo[axis]);
        let width =
            |d: usize, i: usize| f64::from(self.edges[d][i + 1]) - f64::from(self.edges[d][i]);
        let mut area = 0.;
        for j in range(v) {
            for i in range(u) {
                q[u] = i;
                q[v] = j;
                area += apertures[axis].get(q) * width(u, i) * width(v, j);
            }
        }
        area
    }

    fn open_center(&self, apertures: &[Apertures; 3], face: Bounds, axis: usize) -> [f32; 3] {
        let [u, v] = other_axes(axis);
        let mut center = std::array::from_fn(|d| face.center_axis(d) as f32);
        let range = |d| self.axis_index(d, face.lo[d])..self.axis_index(d, face.hi[d]);
        let mut q = [0; 3];
        q[axis] = self.axis_index(axis, face.lo[axis]);
        let width =
            |d: usize, i: usize| f64::from(self.edges[d][i + 1]) - f64::from(self.edges[d][i]);
        let mut area = 0.;
        let mut moment = [0.; 2];
        for j in range(v) {
            for i in range(u) {
                q[u] = i;
                q[v] = j;
                let a = apertures[axis].get(q) * width(u, i) * width(v, j);
                let c = apertures[axis].center(q);
                area += a;
                for k in 0..2 {
                    moment[k] += a * c[k];
                }
            }
        }
        if area > 0. {
            center[u] = (moment[0] / area) as f32;
            center[v] = (moment[1] / area) as f32;
        }
        center
    }
}

#[derive(Clone)]
struct LeafGeometry {
    /// Volume and the component-specific wet wall area of each axial half.
    half: [[[f64; 2]; 2]; 3],
}

fn build_leaf_geometry(
    grid: &OctantGrid,
    mesh: &LocalMesh,
    measures: &[[f64; 4]],
) -> Vec<LeafGeometry> {
    mesh.leaves
        .iter()
        .map(|leaf| {
            let octants = grid.ranges(leaf.bounds_m);
            let centers: [usize; 3] = std::array::from_fn(|axis| {
                grid.axis_index(
                    axis,
                    midpoint(leaf.bounds_m[0][axis], leaf.bounds_m[1][axis]),
                )
            });
            let mut half = [[[0.; 2]; 2]; 3];
            for z in octants[2].clone() {
                for y in octants[1].clone() {
                    for x in octants[0].clone() {
                        let q = [x, y, z];
                        let measure = measures[grid.index(q)];
                        for (axis, center) in centers.into_iter().enumerate() {
                            let side = usize::from(q[axis] >= center);
                            half[axis][side][0] += measure[0];
                            half[axis][side][1] += measure[axis + 1];
                        }
                    }
                }
            }
            LeafGeometry { half }
        })
        .collect()
}

fn cell_leaves(mesh: &LocalMesh) -> Vec<usize> {
    let mut cells = vec![usize::MAX; mesh.cells.len()];
    for (leaf, record) in mesh.leaves.iter().enumerate() {
        if let Some(cell) = record.value_index {
            cells[cell as usize] = leaf;
        }
    }
    cells
}

fn face_bounds(mesh: &LocalMesh, cell_leaf: &[usize]) -> Vec<Bounds> {
    mesh.faces
        .iter()
        .map(|face| {
            let [lo, hi, axis, _] = face.incidence;
            let mut bounds = Bounds {
                lo: [0.; 3],
                hi: [0.; 3],
            };
            if lo != EXTERIOR {
                let leaf = mesh.leaves[cell_leaf[lo as usize]].bounds_m;
                bounds.lo = leaf[0];
                bounds.hi = leaf[1];
            }
            if hi != EXTERIOR {
                let leaf = mesh.leaves[cell_leaf[hi as usize]].bounds_m;
                if lo == EXTERIOR {
                    bounds.lo = leaf[0];
                    bounds.hi = leaf[1];
                } else {
                    for axis in 0..3 {
                        bounds.lo[axis] = bounds.lo[axis].max(leaf[0][axis]);
                        bounds.hi[axis] = bounds.hi[axis].min(leaf[1][axis]);
                    }
                }
            }
            bounds.lo[axis as usize] = face.center[axis as usize];
            bounds.hi[axis as usize] = face.center[axis as usize];
            bounds
        })
        .collect()
}

struct Topology {
    sides: Vec<[Vec<u32>; 6]>,
    bounds: Vec<Bounds>,
    side_area: Vec<[f64; 6]>,
}

fn build_topology(mesh: &LocalMesh, cell_leaf: &[usize]) -> Topology {
    let bounds = face_bounds(mesh, cell_leaf);
    let mut sides: Vec<[Vec<u32>; 6]> = (0..mesh.cells.len())
        .map(|_| std::array::from_fn(|_| Vec::new()))
        .collect();
    for (face, record) in mesh.faces.iter().enumerate() {
        let [lo, hi, axis, _] = record.incidence;
        if lo != EXTERIOR {
            sides[lo as usize][2 * axis as usize + 1].push(face as u32);
        }
        if hi != EXTERIOR {
            sides[hi as usize][2 * axis as usize].push(face as u32);
        }
    }
    let side_area = sides
        .iter()
        .map(|faces| {
            std::array::from_fn(|side| {
                let axis = side / 2;
                faces[side]
                    .iter()
                    .map(|&face| bounds[face as usize].area(axis))
                    .sum()
            })
        })
        .collect();
    Topology {
        sides,
        bounds,
        side_area,
    }
}

fn add_partition(values: &mut Vec<f32>, lo: f32, hi: f32, candidates: &[f32]) {
    values.push(lo);
    values.push(hi);
    for &value in candidates {
        if value > lo && value < hi {
            values.push(value);
        }
    }
}

fn finish_partition(values: &mut Vec<f32>) {
    values.sort_by(f32::total_cmp);
    values.dedup_by(|a, b| *a == *b);
}

fn choose_face(topology: &Topology, cell: u32, axis: usize, side: usize, point: [f64; 3]) -> u32 {
    let [u, v] = other_axes(axis);
    for candidate_side in [side, 1 - side] {
        let faces = &topology.sides[cell as usize][2 * axis + candidate_side];
        if faces.is_empty() {
            continue;
        }
        if let Some(&face) = faces
            .iter()
            .find(|&&face| topology.bounds[face as usize].contains(point, [u, v]))
        {
            return face;
        }
    }
    EXTERIOR
}

struct OpenAreas<'a> {
    grid: &'a OctantGrid,
    apertures: &'a [Apertures; 3],
    scale: Vec<f64>,
    centroids: bool,
}

impl OpenAreas<'_> {
    fn area(&self, bounds: Bounds, axis: usize) -> f64 {
        self.grid.open_area(self.apertures, bounds, axis)
    }

    fn face_patch(&self, face: u32, bounds: Bounds, axis: usize) -> f64 {
        self.area(bounds, axis) * self.scale[face as usize]
    }

    fn center(&self, face: Bounds, axis: usize) -> [f32; 3] {
        if self.centroids {
            self.grid.open_center(self.apertures, face, axis)
        } else {
            [0.; 3]
        }
    }
}

fn allocate_face_measures(
    case: &LocalMacCase,
    mesh: &LocalMesh,
    geometry: &[LeafGeometry],
    topology: &Topology,
    cell_leaf: &[usize],
    openings: &OpenAreas<'_>,
) -> Vec<[f64; 4]> {
    let mut measures = vec![[0., 0., 0., f64::INFINITY]; mesh.faces.len()];
    for cell in 0..mesh.cells.len() {
        let leaf = mesh.leaves[cell_leaf[cell]].bounds_m;
        let width: [f64; 3] =
            std::array::from_fn(|axis| f64::from(leaf[1][axis]) - f64::from(leaf[0][axis]));
        let minimum_width = width[0].min(width[1]).min(width[2]);
        for axis in 0..3 {
            for side in 0..2 {
                let original_side = 2 * axis + side;
                let face_side = if topology.sides[cell][original_side].is_empty() {
                    2 * axis + (1 - side)
                } else {
                    original_side
                };
                let faces = &topology.sides[cell][face_side];
                let whole = topology.side_area[cell][face_side];
                if faces.is_empty() || whole <= 0. {
                    continue;
                }
                let [volume, wall] = geometry[cell_leaf[cell]].half[axis][side];
                for &face in faces {
                    let mut patch = topology.bounds[face as usize];
                    let share = patch.area(axis) / whole;
                    measures[face as usize][0] += volume * share;
                    measures[face as usize][1] += wall * share;
                    measures[face as usize][3] = measures[face as usize][3].min(minimum_width);
                    patch.lo[axis] = leaf[0][axis];
                    patch.hi[axis] = leaf[1][axis];
                    let center = midpoint(leaf[0][axis], leaf[1][axis]);
                    if side == 0 {
                        patch.hi[axis] = center;
                    } else {
                        patch.lo[axis] = center;
                    }
                    for d in (1..3).filter(|&d| d != axis) {
                        for (upper, edge) in [(false, patch.lo[d]), (true, patch.hi[d])] {
                            let tunnel = &case.cell_edges_m[d];
                            if edge
                                != if upper {
                                    tunnel[tunnel.len() - 1]
                                } else {
                                    tunnel[0]
                                }
                            {
                                continue;
                            }
                            let condition = match (d, upper) {
                                (1, false) => case.wind_tunnel.floor,
                                (1, true) => case.wind_tunnel.ceiling,
                                _ => case.wind_tunnel.sides,
                            };
                            if condition == TunnelWall::NoSlip {
                                let mut panel = patch;
                                panel.lo[d] = edge;
                                panel.hi[d] = edge;
                                measures[face as usize][2] +=
                                    2. * openings.area(panel, d) / width[d];
                            }
                        }
                    }
                }
            }
        }
    }
    for (face, measure) in measures.iter_mut().enumerate() {
        if !measure[3].is_finite() {
            let [lo, hi, ..] = mesh.faces[face].incidence;
            let cell = if lo == EXTERIOR { hi } else { lo };
            measure[3] = f64::from(
                mesh.cells[cell as usize].width_inv_diagonal[0]
                    .min(mesh.cells[cell as usize].width_inv_diagonal[1])
                    .min(mesh.cells[cell as usize].width_inv_diagonal[2]),
            );
        }
    }
    measures
}

/// Retain molecular traction from cut walls whose thin fluid cells were sealed.
fn transfer_sealed_wall(
    mesh: &LocalMesh,
    geometry: &[LeafGeometry],
    topology: &Topology,
    cell_leaf: &[usize],
    openings: &OpenAreas<'_>,
    face_measures: &mut [[f64; 4]],
) {
    let sealed: Vec<_> = mesh
        .leaves
        .iter()
        .enumerate()
        .filter(|(_, leaf)| leaf.value_index.is_none() && leaf.fluid_fraction > 0.)
        .collect();
    if sealed.is_empty() {
        return;
    }
    let grid = openings.grid;
    let dims = grid.edges.each_ref().map(|e| e.len() - 1);
    let mut owners = vec![EXTERIOR; dims.into_iter().product()];
    for (cell, &leaf) in cell_leaf.iter().enumerate() {
        let [x, y, z] = grid.ranges(mesh.leaves[leaf].bounds_m);
        for k in z {
            for j in y.clone() {
                let row = grid.index([0, j, k]);
                owners[row + x.start..row + x.end].fill(cell as u32);
            }
        }
    }
    for (leaf_id, leaf) in sealed {
        let half = &geometry[leaf_id].half;
        let projected_area = half.each_ref().map(|h| h[0][1] + h[1][1]);
        // The three tangential weights (1 - n_i²) sum to two on each patch.
        let wall_area = 0.5 * projected_area.iter().sum::<f64>();
        let volume = half[0][0][0] + half[0][1][0];
        if wall_area <= 0. || volume <= 0. {
            continue;
        }
        let gap = volume / wall_area;
        let ranges = grid.ranges(leaf.bounds_m);
        let mut receiving_faces: [Vec<(usize, f64, f64)>; 3] = std::array::from_fn(|_| Vec::new());
        let mut receiving_area = [0.; 3];
        for axis in 0..3 {
            let [u, v] = other_axes(axis);
            let range = &ranges[axis];
            let edges = &grid.edges[axis];
            for (plane, neighbor) in [
                (range.start, range.start.checked_sub(1)),
                (range.end, (range.end < dims[axis]).then_some(range.end)),
            ] {
                let Some(neighbor) = neighbor else { continue };
                let mut q = [0; 3];
                for j in ranges[v].clone() {
                    q[v] = j;
                    for i in ranges[u].clone() {
                        q[u] = i;
                        q[axis] = neighbor;
                        let cell = owners[grid.index(q)];
                        if cell == EXTERIOR {
                            continue;
                        }
                        let point = std::array::from_fn(|d| {
                            let edges = &grid.edges[d];
                            if d == axis {
                                f64::from(edges[plane])
                            } else {
                                0.5 * (f64::from(edges[q[d]]) + f64::from(edges[q[d] + 1]))
                            }
                        });
                        q[axis] = plane;
                        let width = |d: usize| {
                            f64::from(grid.edges[d][q[d] + 1]) - f64::from(grid.edges[d][q[d]])
                        };
                        let area = openings.apertures[axis].get(q) * width(u) * width(v);
                        if area <= 0. {
                            continue;
                        }
                        let bounds = mesh.leaves[cell_leaf[cell as usize]].bounds_m;
                        for component in 0..3 {
                            if projected_area[component] <= 0. {
                                continue;
                            }
                            let center = midpoint(bounds[0][component], bounds[1][component]);
                            let side = usize::from(point[component] >= f64::from(center));
                            let face = choose_face(topology, cell, component, side, point);
                            if face == EXTERIOR {
                                continue;
                            }
                            let distance = gap
                                + (f64::from(mesh.faces[face as usize].center[axis])
                                    - f64::from(edges[plane]))
                                .abs();
                            receiving_area[component] += area;
                            receiving_faces[component].push((face as usize, area, distance));
                        }
                    }
                }
            }
        }
        for component in 0..3 {
            for &(face, area, distance) in &receiving_faces[component] {
                let share = area / receiving_area[component];
                // Keep the recipient's existing wall law independent. The
                // packed explicit wall coefficient already includes this
                // conductance in both force and the transport stability check.
                face_measures[face][2] += projected_area[component] * share / distance;
            }
        }
    }
}

fn tangent_edges(
    mesh: &LocalMesh,
    topology: &Topology,
    cell_leaf: &[usize],
    openings: &OpenAreas<'_>,
    edges: &mut Vec<Edge>,
) {
    for component in 0..3 {
        for (face_id, face) in mesh.faces.iter().enumerate() {
            let [lo_cell, hi_cell, direction, _] = face.incidence;
            let direction = direction as usize;
            if direction == component {
                if lo_cell == EXTERIOR || hi_cell == EXTERIOR {
                    let id = face_id as u32;
                    edges.push(Edge {
                        lo: if lo_cell == EXTERIOR { EXTERIOR } else { id },
                        hi: if hi_cell == EXTERIOR { EXTERIOR } else { id },
                        diffusion: 0.,
                        area: f64::from(face.measure[0]),
                        direction,
                        center: [0.; 3],
                        mass: vec![(id, f64::from(face.measure[0]))],
                        outlet: hi_cell == EXTERIOR,
                    });
                }
                continue;
            }
            let bounds = topology.bounds[face_id];
            let [a, b] = other_axes(direction);
            let mut a_partition = Vec::new();
            let mut b_partition = Vec::new();
            let mut a_values = Vec::new();
            let mut b_values = Vec::new();
            for cell in [lo_cell, hi_cell] {
                if cell == EXTERIOR {
                    continue;
                }
                let leaf = mesh.leaves[cell_leaf[cell as usize]].bounds_m;
                let center = midpoint(leaf[0][component], leaf[1][component]);
                if a == component {
                    a_values.push(center);
                } else {
                    b_values.push(center);
                }
                for side in 0..2 {
                    for &row in &topology.sides[cell as usize][2 * component + side] {
                        a_values.push(topology.bounds[row as usize].lo[a]);
                        a_values.push(topology.bounds[row as usize].hi[a]);
                        b_values.push(topology.bounds[row as usize].lo[b]);
                        b_values.push(topology.bounds[row as usize].hi[b]);
                    }
                }
            }
            add_partition(&mut a_partition, bounds.lo[a], bounds.hi[a], &a_values);
            add_partition(&mut b_partition, bounds.lo[b], bounds.hi[b], &b_values);
            finish_partition(&mut a_partition);
            finish_partition(&mut b_partition);
            for aw in a_partition.windows(2) {
                for bw in b_partition.windows(2) {
                    let mut patch = bounds;
                    (patch.lo[a], patch.hi[a]) = (aw[0], aw[1]);
                    (patch.lo[b], patch.hi[b]) = (bw[0], bw[1]);
                    let area = openings.face_patch(face_id as u32, patch, direction);
                    if area <= 0. {
                        continue;
                    }
                    let point = std::array::from_fn(|d| patch.center_axis(d));
                    let [low, high] = [lo_cell, hi_cell].map(|cell| {
                        if cell == EXTERIOR {
                            return EXTERIOR;
                        }
                        let [lo, hi] = mesh.leaves[cell_leaf[cell as usize]].bounds_m;
                        let center = f64::from(midpoint(lo[component], hi[component]));
                        let side = usize::from(point[component] >= center);
                        choose_face(topology, cell, component, side, point)
                    });
                    let diffusion = if high == EXTERIOR || (low == EXTERIOR && lo_cell != EXTERIOR)
                    {
                        0.
                    } else {
                        // Match the normal spacing of the same primal panel.
                        area * f64::from(face.measure[1])
                    };
                    Edge {
                        lo: low,
                        hi: high,
                        diffusion,
                        area,
                        direction,
                        center: openings.center(patch, direction),
                        mass: vec![(face_id as u32, area)],
                        outlet: hi_cell == EXTERIOR,
                    }
                    .push(edges);
                }
            }
        }
    }
}

fn center_edges(
    mesh: &LocalMesh,
    topology: &Topology,
    geometry: &[LeafGeometry],
    cell_leaf: &[usize],
    openings: &OpenAreas<'_>,
    edges: &mut Vec<Edge>,
) -> Result<(), String> {
    for cell in 0..mesh.cells.len() {
        let leaf_bounds = mesh.leaves[cell_leaf[cell]].bounds_m;
        let leaf = Bounds {
            lo: leaf_bounds[0],
            hi: leaf_bounds[1],
        };
        for component in 0..3 {
            let low_faces = &topology.sides[cell][2 * component];
            let high_faces = &topology.sides[cell][2 * component + 1];
            if low_faces.is_empty() || high_faces.is_empty() {
                continue;
            }
            let [a, b] = other_axes(component);
            let mut a_values = Vec::new();
            let mut b_values = Vec::new();
            for face in low_faces.iter().chain(high_faces) {
                a_values.push(topology.bounds[*face as usize].lo[a]);
                a_values.push(topology.bounds[*face as usize].hi[a]);
                b_values.push(topology.bounds[*face as usize].lo[b]);
                b_values.push(topology.bounds[*face as usize].hi[b]);
            }
            let mut a_partition = Vec::new();
            let mut b_partition = Vec::new();
            add_partition(&mut a_partition, leaf.lo[a], leaf.hi[a], &a_values);
            add_partition(&mut b_partition, leaf.lo[b], leaf.hi[b], &b_values);
            finish_partition(&mut a_partition);
            finish_partition(&mut b_partition);
            let center = midpoint(leaf.lo[component], leaf.hi[component]);
            for aw in a_partition.windows(2) {
                for bw in b_partition.windows(2) {
                    let mut patch = leaf;
                    (patch.lo[a], patch.hi[a]) = (aw[0], aw[1]);
                    (patch.lo[b], patch.hi[b]) = (bw[0], bw[1]);
                    patch.lo[component] = center;
                    patch.hi[component] = center;
                    let point = std::array::from_fn(|d| patch.center_axis(d));
                    let low = choose_face(topology, cell as u32, component, 0, point);
                    let high = choose_face(topology, cell as u32, component, 1, point);
                    if low == EXTERIOR || high == EXTERIOR || low == high {
                        continue;
                    }
                    let area = openings.area(patch, component);
                    if area <= 0. {
                        continue;
                    }
                    let [[low_volume, _], [high_volume, _]] =
                        geometry[cell_leaf[cell]].half[component];
                    let total_volume = low_volume + high_volume;
                    if total_volume <= 0. {
                        return Err("an open dual edge has no supporting fluid volume".into());
                    }
                    let low_weight = high_volume / total_volume;
                    let high_weight = low_volume / total_volume;
                    let mut mass = Vec::with_capacity(14);
                    for (half, (face, weight)) in [(low, low_weight), (high, high_weight)]
                        .into_iter()
                        .enumerate()
                    {
                        let mut axial = patch;
                        let edge = topology.bounds[face as usize].lo[component];
                        axial.lo[component] = edge;
                        axial.hi[component] = edge;
                        mass.push((face, weight * openings.face_patch(face, axial, component)));

                        for direction in [a, b] {
                            let other = if direction == a { b } else { a };
                            for side in 0..2 {
                                for &face in &topology.sides[cell][2 * direction + side] {
                                    let mut panel = topology.bounds[face as usize];
                                    let edge = if side == 0 {
                                        patch.lo[direction]
                                    } else {
                                        patch.hi[direction]
                                    };
                                    if panel.lo[direction] != edge {
                                        continue;
                                    }
                                    panel.lo[other] = panel.lo[other].max(patch.lo[other]);
                                    panel.hi[other] = panel.hi[other].min(patch.hi[other]);
                                    if half == 0 {
                                        panel.hi[component] = panel.hi[component].min(center);
                                    } else {
                                        panel.lo[component] = panel.lo[component].max(center);
                                    }
                                    let signed_weight = if half == side { weight } else { -weight };
                                    let covered = openings.face_patch(face, panel, direction);
                                    if covered > 0. {
                                        mass.push((face, signed_weight * covered));
                                    }
                                }
                            }
                        }
                    }
                    Edge {
                        lo: low,
                        hi: high,
                        diffusion: area / leaf.width(component),
                        area,
                        direction: component,
                        center: openings.center(patch, component),
                        mass,
                        outlet: false,
                    }
                    .push(edges);
                }
            }
        }
    }
    Ok(())
}

/// @entry Build the optional momentum graph for the two-level pressure mesh.
pub(super) fn build(
    surface: &CutSurface,
    case: &LocalMacCase,
    mesh: &LocalMesh,
) -> Result<Geometry, String> {
    let cell_leaf = cell_leaves(mesh);
    if cell_leaf.contains(&usize::MAX) {
        return Err("a retained fluid cell has no leaf record".into());
    }
    let grid = OctantGrid::from_leaves(mesh)?;
    let (measures, apertures) =
        momentum_geometry_all(surface, &grid.edges, case.uses_momentum_centroids())?;
    let geometry = build_leaf_geometry(&grid, mesh, &measures);
    let topology = build_topology(mesh, &cell_leaf);
    let mut scale = Vec::with_capacity(mesh.faces.len());
    for (face, bounds) in mesh.faces.iter().zip(&topology.bounds) {
        let exact = grid.open_area(&apertures, *bounds, face.incidence[2] as usize);
        let primal = f64::from(face.measure[0]);
        if exact <= 0. || (exact / primal - 1.).abs() > 2e-6 {
            return Err("cut-face momentum aperture does not match the pressure mesh".into());
        }
        scale.push(primal / exact);
    }
    let openings = OpenAreas {
        grid: &grid,
        apertures: &apertures,
        scale,
        centroids: case.uses_momentum_centroids(),
    };
    let mut face_measures =
        allocate_face_measures(case, mesh, &geometry, &topology, &cell_leaf, &openings);
    if case.sealed_wall_transfer {
        transfer_sealed_wall(
            mesh,
            &geometry,
            &topology,
            &cell_leaf,
            &openings,
            &mut face_measures,
        );
    }
    let mut edges = Vec::new();
    tangent_edges(mesh, &topology, &cell_leaf, &openings, &mut edges);
    center_edges(
        mesh, &topology, &geometry, &cell_leaf, &openings, &mut edges,
    )?;
    let reconstruction = case.uses_momentum_centroids().then(|| {
        if !case.dual_centroid_reconstruction {
            return mesh
                .faces
                .iter()
                .zip(&topology.bounds)
                .map(|(face, &bounds)| (openings.center(bounds, face.incidence[2] as usize), true))
                .collect();
        }
        let near_surface: Vec<_> = mesh
            .faces
            .iter()
            .map(|f| {
                f.incidence[..2].iter().any(|&cell| {
                    cell != EXTERIOR
                        && geometry[cell_leaf[cell as usize]]
                            .half
                            .iter()
                            .flatten()
                            .any(|m| m[1] > 1e-12)
                })
            })
            .collect();
        let mut active = near_surface.clone();
        // One neighbour ring gives both donors a stencil on the margins of
        // the cut cells. The rest of the domain retains the original flux.
        for edge in &edges {
            if edge.lo != EXTERIOR && edge.hi != EXTERIOR {
                let (lo, hi) = (edge.lo as usize, edge.hi as usize);
                active[lo] |= near_surface[hi];
                active[hi] |= near_surface[lo];
            }
        }
        mesh.faces
            .iter()
            .zip(&topology.bounds)
            .zip(active)
            .map(|((f, &bounds), active)| {
                (openings.center(bounds, f.incidence[2] as usize), active)
            })
            .collect()
    });
    pack(
        face_measures,
        edges,
        case.has_subgrid_stress(),
        reconstruction,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_mesh::build_local_mesh;
    use crate::stl::oriented_cut_surface;

    #[test]
    fn sealed_flat_wall_restores_only_existing_tangential_momentum_rows() {
        let lo = [0.25_f32; 3];
        let hi = [0.75_f32, 0.498_046_875, 0.75];
        let mut stl = vec![0; 80];
        stl.extend(12_u32.to_le_bytes());
        let vertices: [[f32; 3]; 8] = std::array::from_fn(|i| {
            std::array::from_fn(|d| if i & (1 << d) == 0 { lo[d] } else { hi[d] })
        });
        for [a, b, c, d] in [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [1, 3, 7, 5],
            [3, 2, 6, 7],
            [2, 0, 4, 6],
        ] {
            for triangle in [[a, b, c], [a, c, d]] {
                stl.extend([0; 12]);
                for vertex in triangle {
                    for value in vertices[vertex] {
                        stl.extend(value.to_le_bytes());
                    }
                }
                stl.extend([0; 2]);
            }
        }
        let edges: Vec<_> = (0..=8).map(|i| i as f32 / 8.).collect();
        let mut case: LocalMacCase = serde_json::from_value(serde_json::json!({
            "cell_edges_m": [edges, edges, edges],
            "max_cells": 4096,
            "wind_tunnel": {"floor": "slip", "ceiling": "slip", "sides": "slip"},
            "inlet_speed_m_s": 0.3,
            "outlet_pressure_pa": 0.0,
            "density_kg_m3": 1.2,
            "kinematic_viscosity_m2_s": 0.0002,
            "time_step_s": 0.001,
            "max_fractional_volume_imbalance_per_step": 0.00002,
            "inlet_ramp_steps": 15,
            "dual_momentum": true,
            "scale_to_m": 1.0
        }))
        .unwrap();
        let surface = oriented_cut_surface(&stl, case.scale_to_m).unwrap();
        let mesh = build_local_mesh(&surface, &stl, &case).unwrap();
        assert!(
            mesh.report.blockers.is_empty(),
            "{:?}",
            mesh.report.blockers
        );
        assert!(mesh.leaves.iter().any(|leaf| {
            leaf.value_index.is_none() && (leaf.fluid_fraction - 0.03125).abs() < 1e-7
        }));
        let old = build(&surface, &case, &mesh).unwrap().words;
        case.sealed_wall_transfer = true;
        let new = build(&surface, &case, &mesh).unwrap().words;
        let records = old[0] as usize;
        assert_eq!(&old[..4], &new[..4]);
        assert_eq!(&old[records..], &new[records..]);
        for (a, b) in old[4..records]
            .chunks_exact(4)
            .zip(new[4..records].chunks_exact(4))
        {
            assert_eq!(a[0], b[0]);
            assert_eq!(a[2..], b[2..]);
            assert!(f32::from_bits(b[1]) >= f32::from_bits(a[1]));
        }
        for (axis, point) in [(0, [0.5, 0.53125, 0.46875]), (2, [0.46875, 0.53125, 0.5])] {
            let id = mesh
                .faces
                .iter()
                .position(|f| f.incidence[2] == axis && f.center[..3] == point)
                .unwrap();
            let conductance = 4 + 4 * id + 1;
            let expected = 0.0625_f32.powi(2) / (point[1] - hi[1]);
            assert_eq!(old[conductance], 0);
            assert!((f32::from_bits(new[conductance]) - expected).abs() < 5e-7);
        }
        let vertical = mesh
            .faces
            .iter()
            .position(|f| f.incidence[2] == 1 && f.center[..3] == [0.46875, 0.5625, 0.46875])
            .unwrap();
        assert_eq!(new[4 + 4 * vertical + 1], old[4 + 4 * vertical + 1]);
    }
}
