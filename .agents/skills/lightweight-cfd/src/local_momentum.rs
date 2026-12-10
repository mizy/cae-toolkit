//! Shared flux graph on STL-clipped staggered momentum control volumes.
use crate::local_mesh::{LocalMacCase, LocalMesh, EXTERIOR};
use crate::stl::CutSurface;
use crate::stl_cut::momentum_geometry;
use crate::TunnelWall;

#[path = "local_momentum_multilevel.rs"]
mod multilevel;
#[path = "local_momentum_cut_transport.rs"]
mod cut_transport;

type Terms = Vec<(u32, f64)>;

fn index(q: [usize; 3], dims: [usize; 3]) -> usize {
    q[0] + dims[0] * (q[1] + dims[1] * q[2])
}

fn plane(q: [usize; 3], axis: usize, shift: usize) -> [usize; 3] {
    let mut p = q;
    p[axis] += shift;
    p
}

fn adjacent(faces: &[[u32; 6]], i: u32, axis: usize, side: usize) -> u32 {
    if i == EXTERIOR {
        EXTERIOR
    } else {
        faces[i as usize][2 * axis + side]
    }
}

pub(super) struct Edge {
    pub(super) lo: u32,
    pub(super) hi: u32,
    pub(super) diffusion: f64,
    pub(super) area: f64,
    pub(super) direction: usize,
    pub(super) center: [f32; 3],
    pub(super) mass: Terms,
    pub(super) outlet: bool,
}

impl Edge {
    pub(super) fn push(self, edges: &mut Vec<Self>) {
        if self.lo != self.hi {
            edges.push(self);
        }
    }
}

pub(super) struct Geometry {
    pub words: Vec<u32>,
    pub edge_count: u32,
}

pub(super) fn build(
    surface: &CutSurface,
    case: &LocalMacCase,
    mesh: &LocalMesh,
) -> Result<Geometry, String> {
    if mesh.report.refined_parents > 0 {
        return multilevel::build(surface, case, mesh);
    }
    if case.sealed_wall_transfer || case.cut_transport_correction {
        return Err("cut-wall transfer and cut transport require a two-level MAC mesh".into());
    }
    if case.dual_centroid_reconstruction {
        return Err("dual_centroid_reconstruction requires a two-level MAC mesh".into());
    }
    let dims = case.cell_edges_m.each_ref().map(|e| e.len() - 1);
    let mut leaf_of_cell = vec![[0; 3]; mesh.cells.len()];
    for (k, leaf) in mesh.leaves.iter().enumerate() {
        if let Some(i) = leaf.value_index {
            leaf_of_cell[i as usize] =
                [k % dims[0], k / dims[0] % dims[1], k / (dims[0] * dims[1])];
        }
    }
    let mut sides = vec![[EXTERIOR; 6]; mesh.cells.len()];
    for (k, face) in mesh.faces.iter().enumerate() {
        let [lo, hi, axis, _] = face.incidence;
        if lo != EXTERIOR {
            sides[lo as usize][2 * axis as usize + 1] = k as u32;
        }
        if hi != EXTERIOR {
            sides[hi as usize][2 * axis as usize] = k as u32;
        }
    }

    let mut edges = Vec::new();
    let mut face_measures = vec![[0.; 4]; mesh.faces.len()];
    let mut reconstruction = case
        .uses_momentum_centroids()
        .then(|| vec![([0.; 3], false); mesh.faces.len()]);
    // A planar graph has no transverse-span velocity faces.
    let components = if dims[2] == 1 { 2 } else { 3 };
    for axis in 0..components {
        let mut grid = case.cell_edges_m.clone();
        grid[axis] = case.cell_edges_m[axis]
            .windows(2)
            .flat_map(|w| [w[0], w[0] + 0.5 * (w[1] - w[0])])
            .chain(case.cell_edges_m[axis].last().copied())
            .collect();
        let half_dims = grid.each_ref().map(|g| g.len() - 1);
        let reconstruct = reconstruction.is_some();
        let (halves, openings) = momentum_geometry(surface, &grid, axis, reconstruct)?;
        let centroid = |direction: usize, q: [usize; 3]| {
            let [a, b] = openings[direction].center(q);
            let mut point = [0.; 3];
            point[direction] = grid[direction][q[direction]];
            point[(direction + 1) % 3] = a as f32;
            point[(direction + 2) % 3] = b as f32;
            point
        };
        let edge_center = |q: [usize; 3], direction: usize, upper: usize| {
            if reconstruct {
                centroid(direction, plane(q, direction, upper))
            } else {
                [0.; 3]
            }
        };
        let aperture = |q: [usize; 3], direction: usize, upper: usize| {
            let area: f64 = (0..3)
                .filter(|&d| d != direction)
                .map(|d| f64::from(grid[d][q[d] + 1]) - f64::from(grid[d][q[d]]))
                .product();
            openings[direction].get(plane(q, direction, upper)) * area
        };
        let owned = |i: u32, half: usize| {
            let face = adjacent(&sides, i, axis, half);
            if face == EXTERIOR {
                adjacent(&sides, i, axis, 1 - half)
            } else {
                face
            }
        };
        let half_coords = |i: u32, half| {
            let mut q = leaf_of_cell[i as usize];
            q[axis] = 2 * q[axis] + half;
            q
        };
        let split_area = |face: u32, half| {
            let f = &mesh.faces[face as usize];
            let [lo, hi, d, _] = f.incidence;
            let q = half_coords(if lo == EXTERIOR { hi } else { lo }, half);
            aperture(q, d as usize, usize::from(lo != EXTERIOR))
        };

        // A transverse dual face uses its exact subset of the existing
        // pressure-face volume flux. Both incident volumes use one edge.
        for (k, face) in mesh.faces.iter().enumerate() {
            let [lo, hi, direction, _] = face.incidence;
            let direction = direction as usize;
            if direction == axis {
                if let Some(locations) = &mut reconstruction {
                    let upper = usize::from(lo != EXTERIOR);
                    let cell = if lo == EXTERIOR { hi } else { lo };
                    locations[k] = (edge_center(half_coords(cell, upper), axis, upper), true);
                }
                if lo == EXTERIOR || hi == EXTERIOR {
                    Edge {
                        lo: if lo == EXTERIOR { EXTERIOR } else { k as u32 },
                        hi: if hi == EXTERIOR { EXTERIOR } else { k as u32 },
                        diffusion: 0.,
                        area: f64::from(face.measure[0]),
                        direction,
                        center: [0.; 3],
                        mass: vec![(k as u32, f64::from(face.measure[0]))],
                        outlet: hi == EXTERIOR || case.inlet_pressure_pa.is_some(),
                    }
                    .push(&mut edges);
                }
                continue;
            }
            for half in 0..2 {
                let area = split_area(k as u32, half);
                if area == 0. {
                    continue;
                }
                let [low, high] = [owned(lo, half), owned(hi, half)];
                let open_port = hi == EXTERIOR
                    || (lo == EXTERIOR && case.inlet_pressure_pa.is_some());
                let diffusion = if high == EXTERIOR || open_port {
                    0.
                } else if low == EXTERIOR {
                    if lo == EXTERIOR {
                        area * f64::from(face.measure[1])
                    } else {
                        0.
                    }
                } else {
                    area / f64::from(
                        mesh.faces[high as usize].center[direction]
                            - mesh.faces[low as usize].center[direction],
                    )
                };
                Edge {
                    lo: low,
                    hi: high,
                    diffusion,
                    area,
                    direction,
                    center: edge_center(
                        half_coords(if lo == EXTERIOR { hi } else { lo }, half),
                        direction,
                        usize::from(lo != EXTERIOR),
                    ),
                    mass: vec![(k as u32, area)],
                    outlet: open_port,
                }
                .push(&mut edges);
            }
        }

        for (i, &row) in sides.iter().enumerate() {
            let q = [half_coords(i as u32, 0), half_coords(i as u32, 1)];
            let parts = q.map(|q| halves[index(q, half_dims)]);
            let owners = [owned(i as u32, 0), owned(i as u32, 1)];
            for (half, &f) in owners.iter().enumerate() {
                if f == EXTERIOR {
                    continue;
                }
                let [volume, wall_area] = parts[half];
                let cell_width = mesh.cells[i].width_inv_diagonal;
                let minimum_width = cell_width[0].min(cell_width[1]).min(cell_width[2]);
                let mut tunnel_conductance = 0.;
                for d in (1..3).filter(|&d| d != axis) {
                    let width = f64::from(mesh.cells[i].width_inv_diagonal[d]);
                    for upper in [false, true] {
                        let j = q[half][d] + usize::from(upper);
                        if j != if upper { dims[d] } else { 0 } {
                            continue;
                        }
                        let condition = match (d, upper) {
                            (1, false) => case.wind_tunnel.floor,
                            (1, true) => case.wind_tunnel.ceiling,
                            _ => case.wind_tunnel.sides,
                        };
                        if condition == TunnelWall::NoSlip {
                            tunnel_conductance +=
                                2. * aperture(q[half], d, usize::from(upper)) / width;
                        }
                    }
                }
                face_measures[f as usize][0] += volume;
                face_measures[f as usize][1] += wall_area;
                face_measures[f as usize][2] += tunnel_conductance;
                let recorded_width = face_measures[f as usize][3];
                face_measures[f as usize][3] = if recorded_width > 0. {
                    recorded_width.min(f64::from(minimum_width))
                } else {
                    f64::from(minimum_width)
                };
            }
            let area = aperture(q[0], axis, 1);
            if owners[0] == owners[1] || area == 0. {
                continue;
            }
            let [vl, vr] = parts.map(|p| p[0]);
            if vl + vr <= 0. {
                return Err("an open dual edge has no supporting fluid volume".into());
            }
            // Determine the axial mid-plane mass flux from the low and high
            // half volume balances. Any primal divergence is split by volume.
            let (wl, wr) = (vr / (vl + vr), vl / (vl + vr));
            let mut mass = Vec::with_capacity(10);
            for (half, weight) in [wl, wr].into_iter().enumerate() {
                let axial = row[2 * axis + half];
                if axial != EXTERIOR {
                    mass.push((
                        axial,
                        weight * f64::from(mesh.faces[axial as usize].measure[0]),
                    ));
                }
                for d in (0..3).filter(|&d| d != axis) {
                    for side in 0..2 {
                        let f = row[2 * d + side];
                        if f != EXTERIOR {
                            let sign = if half == side { 1. } else { -1. };
                            mass.push((f, sign * weight * split_area(f, half)));
                        }
                    }
                }
            }
            edges.push(Edge {
                lo: owners[0],
                hi: owners[1],
                diffusion: area / f64::from(mesh.cells[i].width_inv_diagonal[axis]),
                area,
                direction: axis,
                center: edge_center(q[0], axis, 1),
                mass,
                outlet: false,
            });
        }
    }
    pack(
        face_measures,
        edges,
        case.has_subgrid_stress(),
        reconstruction,
    )
}

pub(super) fn pack(
    measures: Vec<[f64; 4]>,
    edges: Vec<Edge>,
    subgrid_stress: bool,
    reconstruction: Option<Vec<([f32; 3], bool)>>,
) -> Result<Geometry, String> {
    let mut rows = vec![Vec::new(); measures.len()];
    let mut links = Vec::new();
    let mut terms = Vec::new();
    let mut records = Vec::with_capacity(edges.len() * if subgrid_stress { 7 } else { 6 });
    for (i, edge) in edges.iter().enumerate() {
        for (side, f) in [edge.lo, edge.hi].into_iter().enumerate() {
            if f != EXTERIOR {
                rows[f as usize].push(2 * i as u32 + side as u32);
            }
        }
        records.extend([
            edge.lo,
            edge.hi,
            (edge.diffusion as f32).to_bits(),
            (terms.len() / 2) as u32,
            edge.mass.len() as u32,
            u32::from(edge.outlet) | ((edge.direction as u32) << 1),
        ]);
        if subgrid_stress {
            records.push((edge.area as f32).to_bits());
        }
        for &(face, coefficient) in &edge.mass {
            terms.extend([face, (coefficient as f32).to_bits()]);
        }
    }

    // Four-word header, a four-word row per MAC face, the incidence list,
    // Edge records, mass-flux terms and dynamic words. Subgrid stress adds each
    // open area and its dynamic stability coefficient.
    let mut words = vec![0; 4];
    for (row, [volume, wall_area, tunnel, minimum_width]) in rows.into_iter().zip(measures) {
        let inverse_volume = (1. / volume) as f32;
        let cut_conductance = if wall_area > 0. && volume > 0. {
            wall_area / (0.5 * volume / wall_area).max(0.1 * minimum_width)
        } else {
            0.
        };
        let wall = (cut_conductance + tunnel) as f32;
        if !inverse_volume.is_normal() || !wall.is_finite() || wall < 0. {
            return Err(format!(
                "invalid cut-face momentum volume {volume:e} or wall conductance {wall:e}"
            ));
        }
        words.extend([
            inverse_volume.to_bits(),
            wall.to_bits(),
            links.len() as u32,
            row.len() as u32,
        ]);
        links.extend(row);
    }
    words[0] = words.len() as u32;
    words.extend(links);
    words[1] = words.len() as u32;
    words.extend(records);
    words[2] = words.len() as u32;
    words.extend(terms);
    words[3] = words.len() as u32;
    words.resize(
        words.len() + (2 + usize::from(subgrid_stress)) * edges.len(),
        0,
    );
    if let Some(faces) = reconstruction {
        for (center, active) in faces {
            words.extend(center.map(f32::to_bits));
            words.push(u32::from(active));
        }
        for edge in &edges {
            words.extend(edge.center.map(f32::to_bits));
            words.push((edge.area as f32).to_bits());
        }
    }
    Ok(Geometry {
        words,
        edge_count: edges.len() as u32,
    })
}
