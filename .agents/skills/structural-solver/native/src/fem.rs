//! Linear elastic FEM: T10/T4 element stiffness, sparse solve,
//! stress recovery. Mirrors the Python reference solver exactly (same quadrature,
//! same node ordering) so results agree to floating point precision.

use rayon::prelude::*;
use std::io::{self, Write};

use crate::direct::solve_csr_with_refinement;
use crate::mesh::TetMesh;

const SQRT5: f64 = 2.23606797749979_f64;
const GAUSS4_RST: [[f64; 3]; 4] = [
    [(5.0 - SQRT5) / 20.0; 3],
    [(5.0 + 3.0 * SQRT5) / 20.0, (5.0 - SQRT5) / 20.0, (5.0 - SQRT5) / 20.0],
    [(5.0 - SQRT5) / 20.0, (5.0 + 3.0 * SQRT5) / 20.0, (5.0 - SQRT5) / 20.0],
    [(5.0 - SQRT5) / 20.0, (5.0 - SQRT5) / 20.0, (5.0 + 3.0 * SQRT5) / 20.0],
];

const TET4_DN: [[f64; 3]; 4] = [
    [-1.0, -1.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];
const TET_EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// (10,3) gradients of quadratic tet shape functions at (r,s,t).
/// Node order: corners 0..3, edge midpoints 4..9 on edges
/// (0-1, 1-2, 2-0, 0-3, 1-3, 2-3) — VTK/solver convention.
#[inline]
fn tet10_dn_ref(r: f64, s: f64, t: f64) -> [[f64; 3]; 10] {
    let l0 = 1.0 - r - s - t;
    [
        [(1.0 - 4.0 * l0); 3],                  // 0
        [4.0 * r - 1.0, 0.0, 0.0],              // 1
        [0.0, 4.0 * s - 1.0, 0.0],              // 2
        [0.0, 0.0, 4.0 * t - 1.0],              // 3
        [4.0 * (l0 - r), -4.0 * r, -4.0 * r],   // 4: edge 0-1
        [4.0 * s, 4.0 * r, 0.0],                // 5: edge 1-2
        [-4.0 * s, 4.0 * (l0 - s), -4.0 * s],   // 6: edge 2-0
        [-4.0 * t, -4.0 * t, 4.0 * (l0 - t)],   // 7: edge 0-3
        [4.0 * t, 0.0, 4.0 * r],                // 8: edge 1-3
        [0.0, 4.0 * t, 4.0 * s],                // 9: edge 2-3
    ]
}

/// Isotropic elasticity matrix (Voigt: exx, eyy, ezz, gxy, gyz, gzx).
pub fn elasticity_d(e: f64, nu: f64) -> [[f64; 6]; 6] {
    let c = e / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mut d = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            d[i][j] = if i == j { 1.0 - nu } else { nu };
        }
    }
    for i in 3..6 {
        d[i][i] = (1.0 - 2.0 * nu) / 2.0;
    }
    for i in 0..6 {
        for j in 0..6 {
            d[i][j] *= c;
        }
    }
    d
}

/// (6, 3n) strain-displacement matrix from physical gradients (n,3).
fn build_b(dndx: &[[f64; 3]], nn: usize) -> Vec<[f64; 30]> {
    let mut b = vec![[0.0; 30]; 6];
    for i in 0..nn {
        let n = dndx[i];
        b[0][3 * i] = n[0];
        b[1][3 * i + 1] = n[1];
        b[2][3 * i + 2] = n[2];
        b[3][3 * i] = n[1];
        b[3][3 * i + 1] = n[0];
        b[4][3 * i + 1] = n[2];
        b[4][3 * i + 2] = n[1];
        b[5][3 * i] = n[2];
        b[5][3 * i + 2] = n[0];
    }
    b
}

/// (3n,3n) element stiffness; xe is (10,3) for order 2, (4,3) for order 1.
pub fn element_stiffness_pub(xe: &[[f64; 3]], e: f64, nu: f64, order: u8) -> (Vec<[f64; 30]>, f64) {
    let d = elasticity_d(e, nu);
    element_stiffness(xe, &d, order)
}

fn element_stiffness(xe: &[[f64; 3]], d: &[[f64; 6]; 6], order: u8) -> (Vec<[f64; 30]>, f64) {
    let _nn = if order == 2 { 10 } else { 4 };
    let mut ke = vec![[0.0; 30]; 30];
    let mut vol = 0.0;
    let geometry = ElementGeometry::new(xe);
    if order == 2 {
        for (gp, w) in GAUSS4_RST.iter().zip([0.25; 4]) {
            let dn = tet10_dn_ref(gp[0], gp[1], gp[2]);
            let j = geometry.jacobian(&dn);
            let detj = det3(&j);
            if detj <= 0.0 {
                panic!("non-positive Jacobian {detj:.3e}");
            }
            let inv = inv3(&j);
            let mut dndx = [[0.0; 3]; 10];
            for k in 0..10 {
                for m in 0..3 {
                    // physical gradient = dN @ inv(J).T
                    dndx[k][m] = dn[k][0] * inv[m][0] + dn[k][1] * inv[m][1] + dn[k][2] * inv[m][2];
                }
            }
            let b = build_b(&dndx, 10);
            let mut bt_d = [[0.0; 6]; 30];
            for a in 0..30 {
                for q in 0..6 {
                    let mut acc = 0.0;
                    for p in 0..6 {
                        acc += b[p][a] * d[p][q];
                    }
                    bt_d[a][q] = acc;
                }
            }
            for a in 0..30 {
                for j in 0..30 {
                    let mut acc = 0.0;
                    for q in 0..6 {
                        acc += bt_d[a][q] * b[q][j];
                    }
                    ke[a][j] += w * detj * acc;
                }
            }
            vol += w * detj;
        }
        vol /= 6.0;
        for a in 0..30 {
            for b in 0..30 {
                ke[a][b] /= 6.0;
            }
        }
    } else {
        let j = geometry.corners;
        let detj = det3(&j);
        if detj <= 0.0 {
            panic!("non-positive Jacobian {detj:.3e}");
        }
        let inv = inv3(&j);
        let mut dndx = [[0.0; 3]; 4];
        for k in 0..4 {
            for m in 0..3 {
                dndx[k][m] = TET4_DN[k][0] * inv[m][0] + TET4_DN[k][1] * inv[m][1] + TET4_DN[k][2] * inv[m][2];
            }
        }
        let b = build_b(&dndx, 4);
        let mut bt_d = [[0.0; 6]; 12];
        for a in 0..12 {
            for q in 0..6 {
                let mut acc = 0.0;
                for p in 0..6 {
                    acc += b[p][a] * d[p][q];
                }
                bt_d[a][q] = acc;
            }
        }
        for a in 0..12 {
            for j in 0..12 {
                let mut acc = 0.0;
                for q in 0..6 {
                    acc += bt_d[a][q] * b[q][j];
                }
                ke[a][j] = detj * acc / 6.0;
            }
        }
        vol = detj / 6.0;
    }
    (ke, vol)
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inv3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = det3(m);
    let inv_det = 1.0 / det;
    let mut r = [[0.0; 3]; 3];
    r[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det;
    r[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det;
    r[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det;
    r[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det;
    r[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det;
    r[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det;
    r[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det;
    r[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det;
    r[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det;
    r
}

pub struct SolveResult {
    pub u: Vec<f64>,           // ndof, meters
    pub sigma: Vec<[f64; 6]>,  // (n,6) node-averaged Voigt stress, Pa
    pub volumes: Vec<f64>,
    pub strain_energy: f64,
    pub reaction_sum: [f64; 3],
    pub prescribed_reactions: Vec<(usize, f64)>,
    pub relative_free_residual: f64,
    pub backend: String,
    pub algorithm: &'static str,
    pub gpu_convergence: Option<(usize, f64)>,
    pub equilibrium_refinement: Option<EquilibriumRefinement>,
    pub time_assembly_s: f64,
    pub time_lu_s: f64,
    pub time_stress_s: f64,
}

pub struct EquilibriumRefinement {
    pub steps: usize,
    pub initial_relative_free_residual: f64,
    pub final_relative_free_residual: f64,
}

type BlockRow = Vec<(usize, [[f64; 3]; 3])>;

struct InternalForces {
    values: Vec<f64>,
    doubled_energy: f64,
}

fn quadratic_differences(nodes: &[[f64; 3]; 10]) -> ([[f64; 3]; 3], [[f64; 3]; 6]) {
    let corners = std::array::from_fn(|i| std::array::from_fn(|j| nodes[i + 1][j] - nodes[0][j]));
    let warps = std::array::from_fn(|i| {
        let (a, b) = TET_EDGES[i];
        std::array::from_fn(|j| (nodes[i + 4][j] - nodes[a][j]) - 0.5 * (nodes[b][j] - nodes[a][j]))
    });
    (corners, warps)
}

fn quadratic_gradient(
    corners: &[[f64; 3]; 3],
    warps: &[[f64; 3]; 6],
    dn: &[[f64; 3]; 10],
) -> [[f64; 3]; 3] {
    let mut gradient = *corners;
    for a in 0..3 {
        for b in 0..3 {
            for (edge, offset) in warps.iter().enumerate() {
                gradient[a][b] += dn[edge + 4][a] * offset[b];
            }
        }
    }
    gradient
}

struct ElementGeometry {
    corners: [[f64; 3]; 3],
    warps: Option<[[f64; 3]; 6]>,
}

impl ElementGeometry {
    fn new(nodes: &[[f64; 3]]) -> Self {
        let corners = std::array::from_fn(|i| std::array::from_fn(|j| nodes[i + 1][j] - nodes[0][j]));
        // Affine meshes store the midside nodes as rounded averages. Using
        // only the corners avoids reintroducing that rounding into the map.
        let straight = nodes.len() == 4 || TET_EDGES.iter().enumerate().all(|(edge, &(a, b))| {
            (0..3).all(|j| nodes[4 + edge][j] == 0.5 * (nodes[a][j] + nodes[b][j]))
        });
        let warps = if straight {
            None
        } else {
            Some(quadratic_differences(nodes.try_into().unwrap()).1)
        };
        Self { corners, warps }
    }

    fn jacobian(&self, dn: &[[f64; 3]; 10]) -> [[f64; 3]; 3] {
        self.warps.as_ref().map_or(self.corners, |warps| quadratic_gradient(&self.corners, warps, dn))
    }
}

fn quadrature_forces(mesh: &TetMesh, d: &[[f64; 6]; 6], u: &[f64]) -> Option<InternalForces> {
    let elements = mesh.elements.par_iter().map(|conn| {
        let geometry = ElementGeometry::new(&conn.map(|i| mesh.nodes[i]));
        let (moves, move_warps) = quadratic_differences(&conn.map(|i| [u[3 * i], u[3 * i + 1], u[3 * i + 2]]));
        let mut force = [[0.0; 3]; 10];
        let mut energy = 0.0;
        for gp in GAUSS4_RST {
            let dn = tet10_dn_ref(gp[0], gp[1], gp[2]);
            let j = geometry.jacobian(&dn);
            let det = det3(&j);
            if !det.is_finite() || det <= 0.0 {
                return None;
            }
            let inv = inv3(&j);
            let du = quadratic_gradient(&moves, &move_warps, &dn);
            let grad: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| {
                (0..3).map(|k| inv[i][k] * du[k][j]).sum()
            }));
            let strain = [grad[0][0], grad[1][1], grad[2][2], grad[0][1] + grad[1][0],
                          grad[1][2] + grad[2][1], grad[0][2] + grad[2][0]];
            let stress: [f64; 6] = std::array::from_fn(|q| d[q].iter().zip(strain).map(|(c, e)| c * e).sum());
            let tensor = [[stress[0], stress[3], stress[5]], [stress[3], stress[1], stress[4]],
                          [stress[5], stress[4], stress[2]]];
            let weight = det / 24.0;
            energy += weight * strain.iter().zip(stress).map(|(a, b)| a * b).sum::<f64>();
            for node in 1..10 {
                let gradient: [f64; 3] = std::array::from_fn(|m| {
                    dn[node].iter().zip(inv[m]).map(|(a, b)| a * b).sum()
                });
                for (axis, row) in tensor.iter().enumerate() {
                    force[node][axis] += weight * row.iter().zip(gradient).map(|(a, b)| a * b).sum::<f64>();
                }
            }
        }
        // Partition of unity gives the first nodal force as the negative of the rest.
        force[0] = std::array::from_fn(|axis| -force[1..].iter().map(|f| f[axis]).sum::<f64>());
        Some((force, energy))
    }).collect::<Vec<_>>();
    let mut values = vec![0.0; u.len()];
    let mut doubled_energy = 0.0;
    for (conn, element) in mesh.elements.iter().zip(elements) {
        let (force, energy) = element?;
        for (node, vector) in conn.iter().zip(force) {
            for i in 0..3 {
                values[3 * node + i] += vector[i];
            }
        }
        doubled_energy += energy;
    }
    (doubled_energy.is_finite() && values.iter().all(|x| x.is_finite()))
        .then_some(InternalForces { values, doubled_energy })
}

fn assembled_forces(stiffness: &[BlockRow], u: &[f64]) -> InternalForces {
    let mut values = vec![0.0; u.len()];
    for (row, result) in stiffness.iter().zip(values.chunks_exact_mut(3)) {
        for (column, block) in row {
            for i in 0..3 {
                for j in 0..3 {
                    result[i] += block[i][j] * u[3 * column + j];
                }
            }
        }
    }
    let doubled_energy = u.iter().zip(&values).map(|(a, b)| a * b).sum();
    InternalForces { values, doubled_energy }
}

fn equilibrium_errors(internal: &[f64], loads: &[f64], fixed: &[bool], scale: f64) -> (f64, f64) {
    let mut free_squared = 0.0;
    let mut balance = [0.0; 3];
    for (i, ((force, load), constrained)) in internal.iter().zip(loads).zip(fixed).enumerate() {
        if *constrained {
            balance[i % 3] += force;
        } else {
            balance[i % 3] += load;
            free_squared += (force - load).powi(2);
        }
    }
    (free_squared.sqrt() / scale, balance.iter().map(|x| x * x).sum::<f64>().sqrt() / scale)
}

#[cfg(test)]
mod equilibrium_tests {
    use super::*;

    #[test]
    fn quadratic_internal_forces_are_translation_invariant_for_a_curved_element() {
        let coordinates = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.03125], [0.5, 0.5, 0.0], [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        ];
        let mesh = TetMesh {
            nodes: coordinates.to_vec(),
            elements: vec![std::array::from_fn(|i| i)],
            order: 2,
        };
        let d = elasticity_d(4.0, 0.3);
        let u: Vec<_> = coordinates.iter().flat_map(|p| [p[0] * 0.125, -p[1] * 0.25, p[2] * 0.125]).collect();
        let direct = quadrature_forces(&mesh, &d, &u).unwrap();
        let (k, _) = element_stiffness(&coordinates, &d, 2);
        for (row, actual) in k.iter().zip(&direct.values) {
            let expected: f64 = row.iter().zip(&u).map(|(a, b)| a * b).sum();
            assert!((actual - expected).abs() < 1e-12);
        }
        let translated = TetMesh {
            nodes: coordinates.into_iter().map(|p| p.map(|v| v + 134_217_728.0)).collect(),
            ..mesh
        };
        let translated_u: Vec<_> = u.iter().map(|v| v + 134_217_728.0).collect();
        let shifted = quadrature_forces(&translated, &d, &translated_u).unwrap();
        assert_eq!(direct.values, shifted.values);
        assert_eq!(direct.doubled_energy, shifted.doubled_energy);
    }
}

fn assemble_block_rows(mesh: &TetMesh, d: &[[f64; 6]; 6], nn: usize) -> (Vec<BlockRow>, Vec<f64>) {
    let (element_matrices, volumes): (Vec<_>, Vec<_>) = mesh.elements.par_iter().map(|conn| {
        let coordinates: Vec<[f64; 3]> = conn[..nn].iter().map(|&node| mesh.nodes[node]).collect();
        element_stiffness(&coordinates, d, mesh.order)
    }).unzip();
    let mut incident = vec![Vec::new(); mesh.nodes.len()];
    for (element, conn) in mesh.elements.iter().enumerate() {
        for (local_node, &node) in conn[..nn].iter().enumerate() {
            incident[node].push((element, local_node));
        }
    }

    // Each worker accumulates an independent row of 3×3 nodal blocks.
    let rows = incident.into_par_iter().map(|neighbors| {
        let mut columns: Vec<usize> = neighbors.iter()
            .flat_map(|&(element, _)| mesh.elements[element][..nn].iter().copied())
            .collect();
        columns.sort_unstable();
        columns.dedup();
        let mut row: BlockRow = columns.into_iter().map(|col| (col, [[0.0; 3]; 3])).collect();
        for (element, local_row) in neighbors {
            let stiffness = &element_matrices[element];
            let dof = 3 * local_row;
            for (local_col, &col) in mesh.elements[element][..nn].iter().enumerate() {
                let slot = row.binary_search_by_key(&col, |entry| entry.0).unwrap();
                let block = &mut row[slot].1;
                let column_dof = 3 * local_col;
                for i in 0..3 {
                    for j in 0..3 {
                        block[i][j] += stiffness[dof + i][column_dof + j];
                    }
                }
            }
        }
        row
    }).collect();
    (rows, volumes)
}

/// Write the original elastic operator as CSR with little-endian indices and values.
pub fn write_stiffness_csr(mesh: &TetMesh, d: &[[f64; 6]; 6], mut out: impl Write) -> io::Result<()> {
    let (rows, _) = assemble_block_rows(mesh, d, if mesh.order == 2 { 10 } else { 4 });
    let size = 3 * rows.len();
    let mut offsets = Vec::with_capacity(size + 1);
    let mut used = 0usize;
    offsets.push(0usize);
    for row in &rows {
        for component in 0..3 {
            used += row.iter().flat_map(|(_, block)| block[component]).filter(|value| *value != 0.).count();
            offsets.push(used);
        }
    }
    if size > i32::MAX as usize || used > i32::MAX as usize {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "elastic CSR exceeds 32-bit indexing"));
    }
    out.write_all(&(size as u64).to_le_bytes())?;
    out.write_all(&(used as u64).to_le_bytes())?;
    for offset in offsets {
        out.write_all(&(offset as i32).to_le_bytes())?;
    }
    for row in &rows {
        for i in 0..3 {
            for (node, block) in row {
                for (j, value) in block[i].iter().enumerate() {
                    if *value != 0. {
                        out.write_all(&((3 * node + j) as i32).to_le_bytes())?;
                    }
                }
            }
        }
    }
    for row in &rows {
        for i in 0..3 {
            for (_, block) in row {
                for value in block[i] {
                    if value != 0. {
                        out.write_all(&value.to_le_bytes())?;
                    }
                }
            }
        }
    }
    out.flush()
}

fn constrained_csr(
    rows: &[BlockRow],
    fixed: &[bool],
    prescribed: &[f64],
    rhs: &mut [f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut row_ptr = Vec::with_capacity(fixed.len() + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for (node, row) in rows.iter().enumerate() {
        for i in 0..3 {
            let dof = 3 * node + i;
            if fixed[dof] {
                col_idx.push(dof);
                values.push(1.0);
                rhs[dof] = prescribed.get(dof).copied().unwrap_or(0.0);
            } else {
                for (col, block) in row {
                    for (j, &value) in block[i].iter().enumerate() {
                        let column_dof = 3 * col + j;
                        if fixed[column_dof] {
                            if let Some(&motion) = prescribed.get(column_dof) {
                                rhs[dof] -= value * motion;
                            }
                        } else if value != 0.0 {
                            col_idx.push(column_dof);
                            values.push(value);
                        }
                    }
                }
            }
            row_ptr.push(values.len());
        }
    }
    (row_ptr, col_idx, values)
}

pub fn solve_linear(
    mesh: &TetMesh,
    e: f64,
    nu: f64,
    fixed_dofs: &std::collections::HashSet<usize>,
    load_vector: &[f64],
    backend: &str,
) -> SolveResult {
    solve_with_elasticity(mesh, &elasticity_d(e, nu), fixed_dofs, load_vector, backend)
}

pub fn solve_with_elasticity(
    mesh: &TetMesh,
    d: &[[f64; 6]; 6],
    fixed_dofs: &std::collections::HashSet<usize>,
    load_vector: &[f64],
    backend: &str,
) -> SolveResult {
    solve_with_prescribed(mesh, d, fixed_dofs, load_vector, &[], backend)
}

/// Solve with optional nonzero displacement values, in meters, at the constrained DOFs.
pub fn solve_with_prescribed(
    mesh: &TetMesh,
    d: &[[f64; 6]; 6],
    fixed_dofs: &std::collections::HashSet<usize>,
    load_vector: &[f64],
    prescribed: &[(usize, f64)],
    backend: &str,
) -> SolveResult {
    let n = mesh.nodes.len();
    let ndof = 3 * n;
    let t0 = std::time::Instant::now();

    let nn = if mesh.order == 2 { 10 } else { 4 };
    let (stiffness, volumes) = assemble_block_rows(mesh, d, nn);
    let mut fixed = vec![false; ndof];
    for &dof in fixed_dofs {
        fixed[dof] = true;
    }
    let mut rhs = load_vector.to_vec();
    let mut boundary_m = Vec::new();
    if !prescribed.is_empty() {
        boundary_m.resize(ndof, 0.0);
        for &(i, displacement) in prescribed {
            assert!(fixed_dofs.contains(&i) && displacement.is_finite());
            boundary_m[i] = displacement;
        }
    }
    let (row_ptr, col_idx, values) = constrained_csr(&stiffness, &fixed, &boundary_m, &mut rhs);
    let time_assembly_s = t0.elapsed().as_secs_f64();

    // solve
    let t1 = std::time::Instant::now();
    let scale = rhs.iter().zip(&fixed)
        .filter(|(_, constrained)| !**constrained)
        .map(|(value, _)| value * value)
        .sum::<f64>().sqrt();
    let mut internal = None;
    let mut equilibrium_refinement = None;
    let (u, algorithm, gpu_convergence) = if backend == "gpu" {
        let gpu_index = |index| u32::try_from(index).expect("GPU CSR index exceeds u32");
        let system = structural_core::LinearSystem {
            row_ptr: row_ptr.into_iter().map(gpu_index).collect(),
            col_idx: col_idx.into_iter().map(gpu_index).collect(),
            values,
            rhs,
            reuse_reference: false,
            reference: None,
        };
        let result = pollster::block_on(structural_core::solve(&system,"gpu",1e-5,6000)).expect("GPU solve failed");
        assert!(
            result.converged,
            "GPU did not converge after {} iterations (relative residual {:.3e})",
            result.iterations,
            result.relative_residual
        );
        let convergence = (result.iterations, result.relative_residual);
        (result.solution, "wgpu PCG", Some(convergence))
    } else {
        let (displacement, algorithm) = solve_csr_with_refinement(
            row_ptr, col_idx, values, &rhs, |u, solve| {
                let assembled = assembled_forces(&stiffness, u);
                let (free, balance) = if scale > 0.0 && scale.is_finite() {
                    equilibrium_errors(&assembled.values, load_vector, &fixed, scale)
                } else {
                    (0.0, 0.0)
                };
                internal = Some(assembled);
                if mesh.order != 2 || free.max(balance) <= 1e-7 {
                    return;
                }
                let Some(mut current) = quadrature_forces(mesh, d, u) else { return };
                let mut errors = equilibrium_errors(&current.values, load_vector, &fixed, scale);
                let initial_relative_free_residual = errors.0;
                let mut steps = 0;
                for _ in 0..2 {
                    let residual: Vec<f64> = load_vector.iter().zip(&current.values).zip(&fixed)
                        .map(|((load, force), constrained)| if *constrained { 0.0 } else { load - force })
                        .collect();
                    let correction = solve(&residual);
                    let trial: Vec<f64> = u.iter().zip(correction).map(|(value, change)| value + change).collect();
                    let Some(candidate) = quadrature_forces(mesh, d, &trial) else { break };
                    let trial_errors = equilibrium_errors(&candidate.values, load_vector, &fixed, scale);
                    let work = (0..ndof).map(|i| {
                        let force = if fixed[i] { candidate.values[i] } else { load_vector[i] };
                        force * trial[i]
                    }).sum::<f64>();
                    if !trial_errors.0.is_finite() || !trial_errors.1.is_finite()
                        || trial_errors.0 > 1e-5
                        || trial_errors.0.max(trial_errors.1) >= errors.0.max(errors.1)
                        || trial_errors.1 > balance.max(1e-7)
                        || !work.is_finite() || work <= 0.0
                        || (candidate.doubled_energy / work - 1.0).abs() > 1e-6
                    {
                        break;
                    }
                    steps += 1;
                    current = candidate;
                    errors = trial_errors;
                    u.copy_from_slice(&trial);
                    if errors.0.max(errors.1) <= 1e-7 {
                        break;
                    }
                }
                if steps > 0 {
                    equilibrium_refinement = Some(EquilibriumRefinement {
                        steps, initial_relative_free_residual, final_relative_free_residual: errors.0,
                    });
                    internal = Some(current);
                }
            },
        ).expect("direct solve failed");
        (displacement, algorithm, None)
    };
    let time_lu_s = t1.elapsed().as_secs_f64();

    // Recover reactions and energy with the operator that supplied the equilibrium solve.
    let t2 = std::time::Instant::now();
    let internal = internal.unwrap_or_else(|| assembled_forces(&stiffness, &u));
    let mut reaction_sum = [0.0; 3];
    let mut prescribed_reactions = Vec::new();
    for (dof, constrained) in fixed.iter().enumerate() {
        if *constrained {
            let reaction = internal.values[dof] - load_vector[dof];
            reaction_sum[dof % 3] += reaction;
            if !prescribed.is_empty() {
                prescribed_reactions.push((dof, reaction));
            }
        }
    }
    let relative_free_residual = equilibrium_errors(&internal.values, load_vector, &fixed,
                                                     if scale > 0.0 { scale } else { 1.0 }).0;

    // node-averaged stress (volume weighted, all 10 nodes) + volumes
    let mut acc = vec![[0.0f64; 6]; n];
    let mut wacc = vec![0.0f64; n];
    for (conn, &vol) in mesh.elements.iter().zip(&volumes) {
        let xe: Vec<[f64; 3]> = conn[..nn].iter().map(|&i| mesh.nodes[i]).collect();
        let ue: Vec<f64> = conn[..nn]
            .iter()
            .flat_map(|&i| [u[3 * i], u[3 * i + 1], u[3 * i + 2]])
            .collect();
        let sig = element_stress(&xe, d, mesh.order, &ue);
        for k in 0..nn {
            let i = conn[k];
            for q in 0..6 {
                acc[i][q] += vol * sig[k][q];
            }
            wacc[i] += vol;
        }
    }
    let mut sigma = vec![[0.0f64; 6]; n];
    for i in 0..n {
        if wacc[i] > 0.0 {
            for q in 0..6 {
                sigma[i][q] = acc[i][q] / wacc[i];
            }
        }
    }
    let time_stress_s = t2.elapsed().as_secs_f64();

    SolveResult {
        u,
        sigma,
        volumes,
        strain_energy: 0.5 * internal.doubled_energy,
        reaction_sum,
        prescribed_reactions,
        relative_free_residual,
        backend: backend.into(),
        algorithm,
        gpu_convergence,
        equilibrium_refinement,
        time_assembly_s,
        time_lu_s,
        time_stress_s,
    }
}

/// Element-averaged Voigt stress (6,) at the element centroid/average of gauss points.
fn element_stress(xe: &[[f64; 3]], d: &[[f64; 6]; 6], order: u8, ue: &[f64]) -> [[f64; 6]; 10] {
    let _nn = if order == 2 { 10 } else { 4 };
    let mut sig = [[0.0; 6]; 10];
    let geometry = ElementGeometry::new(xe);
    if order == 2 {
        let mut s = [0.0; 6];
        for (gp, w) in GAUSS4_RST.iter().zip([0.25; 4]) {
            let dn = tet10_dn_ref(gp[0], gp[1], gp[2]);
            let j = geometry.jacobian(&dn);
            let inv = inv3(&j);
            let mut dndx = [[0.0; 3]; 10];
            for k in 0..10 {
                for m in 0..3 {
                    // physical gradient = dN @ inv(J).T
                    dndx[k][m] = dn[k][0] * inv[m][0] + dn[k][1] * inv[m][1] + dn[k][2] * inv[m][2];
                }
            }
            let b = build_b(&dndx, 10);
            let eps = strain_from_b(&b, 30, ue);
            for q in 0..6 {
                let mut acc = 0.0;
                for p in 0..6 {
                    acc += d[q][p] * eps[p];
                }
                s[q] += w * acc;
            }
        }
        for k in 0..10 {
            sig[k] = s;
        }
    } else {
        let j = geometry.corners;
        let inv = inv3(&j);
        let mut dndx = [[0.0; 3]; 4];
        for k in 0..4 {
            for m in 0..3 {
                dndx[k][m] = TET4_DN[k][0] * inv[m][0] + TET4_DN[k][1] * inv[m][1] + TET4_DN[k][2] * inv[m][2];
            }
        }
        let b = build_b(&dndx, 4);
        let eps = strain_from_b(&b, 12, ue);
        for q in 0..6 {
            let mut acc = 0.0;
            for p in 0..6 {
                acc += d[q][p] * eps[p];
            }
            sig[0][q] = acc;
        }
        for k in 1..4 {
            sig[k] = sig[0];
        }
    }
    sig
}

fn strain_from_b(b: &[[f64; 30]], ncols: usize, ue: &[f64]) -> [f64; 6] {
    let mut eps = [0.0; 6];
    for q in 0..6 {
        let mut acc = 0.0;
        for c in 0..ncols {
            acc += b[q][c] * ue[c];
        }
        eps[q] = acc;
    }
    eps
}

pub fn von_mises(sigma: &[[f64; 6]]) -> Vec<f64> {
    sigma
        .iter()
        .map(|s| {
            let sxx = s[0];
            let syy = s[1];
            let szz = s[2];
            let txy = s[3];
            let tyz = s[4];
            let tzx = s[5];
            (0.5 * ((sxx - syy).powi(2) + (syy - szz).powi(2) + (szz - sxx).powi(2))
                + 3.0 * (txy * txy + tyz * tyz + tzx * tzx))
            .sqrt()
        })
        .collect()
}

/// load point displacement delta along force direction and stiffness k = |F|/delta.
pub fn stiffness(u: &[f64], load_nodes: &[usize], force: &[f64; 3]) -> (f64, f64) {
    let fmag = (force[0].powi(2) + force[1].powi(2) + force[2].powi(2)).sqrt();
    if fmag <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let dir = [force[0] / fmag, force[1] / fmag, force[2] / fmag];
    let mut delta = 0.0;
    for &i in load_nodes {
        delta += u[3 * i] * dir[0] + u[3 * i + 1] * dir[1] + u[3 * i + 2] * dir[2];
    }
    delta /= load_nodes.len() as f64;
    if delta.abs() < 1e-30 {
        (delta, f64::INFINITY)
    } else {
        (delta, fmag / delta)
    }
}

pub fn face_nodes(nodes: &[[f64; 3]], face: &str) -> Result<Vec<usize>, String> {
    let axis = match face.as_bytes()[0] {
        b'x' => 0usize,
        b'y' => 1,
        b'z' => 2,
        _ => return Err(format!("bad face {face}")),
    };
    let is_min = face.ends_with("_min");
    let is_max = face.ends_with("_max");
    if !is_min && !is_max {
        return Err(format!("bad face {face}"));
    }
    let v: Vec<f64> = nodes.iter().map(|p| p[axis]).collect();
    let lo = v.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let tol = 1e-7 * (hi - lo).abs() + 1e-14;
    let target = if is_min { lo } else { hi };
    Ok(nodes
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if (p[axis] - target).abs() <= tol {
                Some(i)
            } else {
                None
            }
        })
        .collect())
}

pub fn build_load_vector(n: usize, loads: &[(String, [f64; 3])], nodes: &[[f64; 3]]) -> (Vec<f64>, Vec<usize>) {
    let ndof = 3 * n;
    let mut b = vec![0.0; ndof];
    let mut load_nodes = Vec::new();
    for (face, force) in loads {
        let idx = face_nodes(nodes, face).expect("bad face in load");
        let per = [force[0] / idx.len() as f64, force[1] / idx.len() as f64, force[2] / idx.len() as f64];
        for &i in &idx {
            for k in 0..3 {
                b[3 * i + k] += per[k];
            }
        }
        load_nodes.extend(idx);
    }
    (b, load_nodes)
}
