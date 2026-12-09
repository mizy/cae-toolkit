//! Sparse Cartesian cut geometry and the shared native/WebGPU aperture layout.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub(super) fn default_minimum_fluid_fraction() -> f32 {
    0.05
}

/// Fractions of the uncut cell volume and Cartesian face area. Cell indices
/// are x-fast, then y, then z. Inlet face indices are y-fast, then z.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CutGeometry {
    #[serde(default = "default_minimum_fluid_fraction")]
    pub minimum_fluid_fraction: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fluid_volume_fractions: Vec<(usize, f32)>,
    /// A face is owned by the cell on its negative side. Axes 0, 1, 2 denote
    /// x, y, z. The positive outer x face is the physical outlet.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub positive_face_open_fractions: Vec<(usize, u8, f32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inlet_face_open_fractions: Vec<(usize, f32)>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CutGeometryDiagnostics {
    pub minimum_fluid_fraction: f32,
    pub input_fluid_volume_m3: f64,
    pub active_fluid_volume_m3: f64,
    pub discarded_fluid_volume_m3: f64,
    pub discarded_fluid_volume_fraction: f64,
    pub input_cut_cells: usize,
    pub active_cut_cells: usize,
    pub discarded_cells: usize,
    pub closed_discarded_shared_faces: usize,
    pub closed_discarded_boundary_faces: usize,
    pub closed_discarded_face_area_m2: f64,
    pub inlet_open_area_m2: f64,
    pub outlet_open_area_m2: f64,
}

pub(crate) struct PreparedCutGeometry {
    pub mask: Vec<u32>,
    /// One `[positive_x, positive_y, positive_z, volume]` per MAC cell,
    /// followed by `[negative_x, 0, 0, 0]` per inlet row.
    pub packed: Vec<[f32; 4]>,
    pub diagnostics: CutGeometryDiagnostics,
    dims: [usize; 3],
}

fn valid_fraction(fraction: f32) -> bool {
    fraction == 0. || ((0. ..=1.).contains(&fraction) && fraction.is_normal())
}

fn coordinates(cell: usize, [nx, ny, _]: [usize; 3]) -> [usize; 3] {
    [cell % nx, cell / nx % ny, cell / (nx * ny)]
}

fn plus(cell: usize, axis: usize, [nx, ny, nz]: [usize; 3]) -> Option<usize> {
    let [x, y, _] = coordinates(cell, [nx, ny, nz]);
    match axis {
        0 => (x + 1 < nx).then_some(cell + 1),
        1 => (y + 1 < ny).then_some(cell + nx),
        2 => Some((cell + nx * ny) % (nx * ny * nz)),
        _ => unreachable!("the positive face axis is validated"),
    }
}

fn minus(cell: usize, axis: usize, [nx, ny, nz]: [usize; 3]) -> Option<usize> {
    let [x, y, z] = coordinates(cell, [nx, ny, nz]);
    match axis {
        0 => (x > 0).then(|| cell - 1),
        1 => (y > 0).then(|| cell - nx),
        2 => Some(if z > 0 {
            cell - nx * ny
        } else {
            cell + (nz - 1) * nx * ny
        }),
        _ => unreachable!("the negative face axis is validated"),
    }
}

fn metric_widths(edges: &[Vec<f32>; 3]) -> [Vec<f64>; 3] {
    edges.each_ref().map(|axis| {
        axis.windows(2)
            .map(|e| f64::from(e[1]) - f64::from(e[0]))
            .collect()
    })
}

impl CutGeometry {
    /// @entry Validate sparse geometry and materialize working apertures once.
    pub(crate) fn prepare(
        &self,
        dims: [usize; 3],
        raw_mask: &[u32],
        edges: &[Vec<f32>; 3],
    ) -> Result<PreparedCutGeometry, String> {
        let [nx, ny, nz] = dims;
        let n = nx
            .checked_mul(ny)
            .and_then(|plane| plane.checked_mul(nz))
            .ok_or("cut geometry lattice size overflow")?;
        let rows = ny
            .checked_mul(nz)
            .ok_or("cut geometry inlet size overflow")?;
        if dims.contains(&0) || raw_mask.len() != n || raw_mask.iter().any(|&cell| cell > 1) {
            return Err("cut geometry does not match the supplied binary voxel lattice".into());
        }
        if edges.iter().zip(dims).any(|(axis, cells)| {
            axis.len().checked_sub(1) != Some(cells)
                || axis.iter().any(|&value| !value.is_finite())
                || axis.windows(2).any(|pair| pair[1] <= pair[0])
        }) {
            return Err("cut geometry requires finite increasing cell edges on each axis".into());
        }
        let threshold = self.minimum_fluid_fraction;
        if threshold <= 0. || !valid_fraction(threshold) {
            return Err("cut geometry minimum_fluid_fraction must be in (0, 1]".into());
        }

        let mut packed = vec![[f32::NAN; 4]; n + rows];
        for &(cell, fraction) in &self.fluid_volume_fractions {
            if cell >= n || !valid_fraction(fraction) || fraction == 0. || raw_mask[cell] != 0 {
                return Err(format!("invalid cut fluid volume at cell {cell}; zero-volume cells belong in solid_runs"));
            }
            if !packed[cell][3].is_nan() {
                return Err(format!("duplicate cut fluid volume at cell {cell}"));
            }
            packed[cell][3] = fraction;
        }
        for &(cell, axis, fraction) in &self.positive_face_open_fractions {
            if cell >= n || axis > 2 || !valid_fraction(fraction) {
                return Err(format!("invalid cut aperture at cell {cell}, axis {axis}"));
            }
            let entry = &mut packed[cell][axis as usize];
            if !entry.is_nan() {
                return Err(format!(
                    "duplicate cut aperture at cell {cell}, axis {axis}"
                ));
            }
            *entry = fraction;
        }
        for &(row, fraction) in &self.inlet_face_open_fractions {
            if row >= rows || !valid_fraction(fraction) {
                return Err(format!("invalid cut inlet aperture at row {row}"));
            }
            let entry = &mut packed[n + row][0];
            if !entry.is_nan() {
                return Err(format!("duplicate cut inlet aperture at row {row}"));
            }
            *entry = fraction;
        }

        let widths = metric_widths(edges);
        let mut mask = raw_mask.to_vec();
        let mut diagnostics = CutGeometryDiagnostics {
            minimum_fluid_fraction: threshold,
            input_fluid_volume_m3: 0.,
            active_fluid_volume_m3: 0.,
            discarded_fluid_volume_m3: 0.,
            discarded_fluid_volume_fraction: 0.,
            input_cut_cells: 0,
            active_cut_cells: 0,
            discarded_cells: 0,
            closed_discarded_shared_faces: 0,
            closed_discarded_boundary_faces: 0,
            closed_discarded_face_area_m2: 0.,
            inlet_open_area_m2: 0.,
            outlet_open_area_m2: 0.,
        };
        for cell in 0..n {
            if raw_mask[cell] != 0 {
                packed[cell][3] = 0.;
                continue;
            }
            let slot = &mut packed[cell][3];
            let fraction = if slot.is_nan() { 1. } else { *slot };
            let coord = coordinates(cell, dims);
            let complete_volume = (0..3).map(|a| widths[a][coord[a]]).product::<f64>();
            let volume = complete_volume * f64::from(fraction);
            diagnostics.input_fluid_volume_m3 += volume;
            diagnostics.input_cut_cells += usize::from(fraction < 1.);
            if fraction < threshold {
                mask[cell] = 1;
                *slot = 0.;
                diagnostics.discarded_cells += 1;
                diagnostics.discarded_fluid_volume_m3 += volume;
            } else {
                *slot = fraction;
                diagnostics.active_fluid_volume_m3 += volume;
                diagnostics.active_cut_cells += usize::from(fraction < 1.);
            }
        }
        if diagnostics.active_fluid_volume_m3 <= 0. {
            return Err("cut geometry has no fluid after applying the volume threshold".into());
        }
        diagnostics.discarded_fluid_volume_fraction =
            diagnostics.discarded_fluid_volume_m3 / diagnostics.input_fluid_volume_m3;

        for cell in 0..n {
            let coord = coordinates(cell, dims);
            let h = std::array::from_fn::<_, 3, _>(|a| widths[a][coord[a]]);
            let areas = [h[1] * h[2], h[0] * h[2], h[0] * h[1]];
            for (axis, area) in areas.into_iter().enumerate() {
                let neighbor = plus(cell, axis, dims);
                let raw_open =
                    raw_mask[cell] == 0 && neighbor.map_or(axis == 0, |j| raw_mask[j] == 0);
                let slot = &mut packed[cell][axis];
                if !raw_open && *slot > 0. {
                    return Err(format!("positive cut aperture into a solid or sealed boundary at cell {cell}, axis {axis}"));
                }
                let fraction = if slot.is_nan() {
                    f32::from(u8::from(raw_open))
                } else {
                    *slot
                };
                let closes = mask[cell] != 0 || neighbor.is_some_and(|j| mask[j] != 0);
                if closes && fraction > 0. {
                    *slot = 0.;
                    if neighbor.is_some() {
                        diagnostics.closed_discarded_shared_faces += 1;
                    } else {
                        diagnostics.closed_discarded_boundary_faces += 1;
                    }
                    diagnostics.closed_discarded_face_area_m2 += area * f64::from(fraction);
                } else {
                    *slot = fraction;
                    if axis == 0 && neighbor.is_none() {
                        diagnostics.outlet_open_area_m2 += area * f64::from(fraction);
                    }
                }
            }
        }
        let mut start = None;
        for row in 0..rows {
            let cell = row * nx;
            let slot = &mut packed[n + row];
            if raw_mask[cell] != 0 && slot[0] > 0. {
                return Err(format!(
                    "positive cut inlet aperture into a solid at row {row}"
                ));
            }
            let fraction = if slot[0].is_nan() {
                f32::from(u8::from(raw_mask[cell] == 0))
            } else {
                slot[0]
            };
            let area = widths[1][row % ny] * widths[2][row / ny] * f64::from(fraction);
            if mask[cell] != 0 && fraction > 0. {
                *slot = [0.; 4];
                diagnostics.closed_discarded_boundary_faces += 1;
                diagnostics.closed_discarded_face_area_m2 += area;
            } else {
                *slot = [fraction, 0., 0., 0.];
                diagnostics.inlet_open_area_m2 += area;
                if fraction > 0. {
                    start.get_or_insert(cell);
                }
            }
        }
        let start = start.ok_or("cut geometry has no open inlet faces after filtering")?;
        if diagnostics.outlet_open_area_m2 <= 0. {
            return Err("cut geometry has no open outlet faces after filtering".into());
        }

        // A zero-area connection does not give a pressure path. Every working
        // cell must be connected by shared open faces to the pressure outlet.
        let mut seen = vec![false; n];
        let mut todo = VecDeque::from([start]);
        seen[start] = true;
        let mut reached = 0;
        while let Some(cell) = todo.pop_front() {
            reached += 1;
            for axis in 0..3 {
                let neighbors = [
                    plus(cell, axis, dims).filter(|_| packed[cell][axis] > 0.),
                    minus(cell, axis, dims).filter(|&neighbor| packed[neighbor][axis] > 0.),
                ];
                for neighbor in neighbors.into_iter().flatten() {
                    if !seen[neighbor] {
                        seen[neighbor] = true;
                        todo.push_back(neighbor);
                    }
                }
            }
        }
        if reached != mask.iter().filter(|&&cell| cell == 0).count() {
            return Err(
                "cut geometry has an isolated fluid region after closing or filtering faces".into(),
            );
        }

        Ok(PreparedCutGeometry {
            mask,
            packed,
            diagnostics,
            dims,
        })
    }
}

impl PreparedCutGeometry {
    pub(crate) fn validate_inlet_profile(
        &self,
        profile: &[f32],
        edges: &[Vec<f32>; 3],
    ) -> Result<(), String> {
        let [_, ny, nz] = self.dims;
        if profile.len() != ny * nz {
            return Err("cut axial inlet profile must contain one multiplier per y,z face".into());
        }
        let widths = metric_widths(edges);
        let inlet = &self.packed[self.mask.len()..];
        let mut flux_scale = 0.;
        for (row, (&weight, fraction)) in profile.iter().zip(inlet.iter().map(|v| v[0])).enumerate()
        {
            if !weight.is_finite()
                || (fraction > 0. && weight <= 0.)
                || (fraction == 0. && weight != 0.)
            {
                return Err(format!("cut inlet weight at row {row} must be positive on an open face and zero on a closed face"));
            }
            flux_scale +=
                widths[1][row % ny] * widths[2][row / ny] * f64::from(fraction) * f64::from(weight);
        }
        if (flux_scale / self.diagnostics.inlet_open_area_m2 - 1.).abs() > 1e-5 {
            return Err(
                "cut axial inlet profile must have an open-area-weighted mean of one".into(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edges() -> [Vec<f32>; 3] {
        std::array::from_fn(|_| vec![0., 1., 2.])
    }

    // Exact intersections with the half-space y < 0.5 + 0.5*x.
    fn tilted_plane() -> CutGeometry {
        CutGeometry {
            minimum_fluid_fraction: 0.05,
            fluid_volume_fractions: vec![(0, 0.75), (3, 0.25), (4, 0.75), (7, 0.25)],
            positive_face_open_fractions: vec![
                (0, 2, 0.75),
                (3, 0, 0.5),
                (3, 2, 0.25),
                (4, 2, 0.75),
                (7, 0, 0.5),
                (7, 2, 0.25),
            ],
            inlet_face_open_fractions: vec![(0, 0.5), (2, 0.5)],
        }
    }

    #[test]
    fn tilted_plane_uses_exact_shared_aperture_and_physical_port_areas() {
        let cut = tilted_plane()
            .prepare([2; 3], &[0, 0, 1, 0, 0, 0, 1, 0], &edges())
            .unwrap();
        assert_eq!(cut.packed[0], [1., 0., 0.75, 0.75]);
        assert_eq!(cut.packed[1][1], 1.);
        assert_eq!(cut.packed[3], [0.5, 0., 0.25, 0.25]);
        assert_eq!(cut.packed[4][2], 0.75);
        assert_eq!(cut.packed[8], [0.5, 0., 0., 0.]);
        assert_eq!(cut.diagnostics.input_fluid_volume_m3, 4.);
        assert_eq!(cut.diagnostics.inlet_open_area_m2, 1.);
        assert_eq!(cut.diagnostics.outlet_open_area_m2, 3.);
        cut.validate_inlet_profile(&[1., 0., 1., 0.], &edges())
            .unwrap();
        assert!(cut
            .validate_inlet_profile(&[1., 1., 1., 0.], &edges())
            .is_err());
    }

    #[test]
    fn removing_a_small_cell_closes_every_shared_incident_face_once() {
        let mut geometry = tilted_plane();
        geometry.minimum_fluid_fraction = 0.3;
        let cut = geometry
            .prepare([2; 3], &[0, 0, 1, 0, 0, 0, 1, 0], &edges())
            .unwrap();
        assert_eq!(cut.mask, [0, 0, 1, 1, 0, 0, 1, 1]);
        assert_eq!(cut.packed[1][1], 0.);
        assert_eq!(cut.packed[3], [0.; 4]);
        assert_eq!(cut.diagnostics.discarded_fluid_volume_m3, 0.5);
        assert_eq!(cut.diagnostics.active_fluid_volume_m3, 3.5);
        assert_eq!(cut.diagnostics.discarded_fluid_volume_fraction, 0.125);
        assert_eq!(cut.diagnostics.closed_discarded_shared_faces, 4);
        assert_eq!(cut.diagnostics.closed_discarded_boundary_faces, 2);
        assert_eq!(cut.diagnostics.closed_discarded_face_area_m2, 3.5);
        assert_eq!(cut.diagnostics.outlet_open_area_m2, 2.);
    }

    #[test]
    fn rejects_duplicate_solid_and_disconnecting_apertures() {
        let raw = &[0, 0, 1, 0, 0, 0, 1, 0];
        let mut geometry = tilted_plane();
        geometry.positive_face_open_fractions.push((3, 0, 0.));
        assert!(geometry
            .prepare([2; 3], raw, &edges())
            .err()
            .unwrap()
            .contains("duplicate"));
        geometry.positive_face_open_fractions.pop();
        geometry.positive_face_open_fractions.push((0, 1, 0.2));
        assert!(geometry
            .prepare([2; 3], raw, &edges())
            .err()
            .unwrap()
            .contains("solid"));
        geometry.positive_face_open_fractions.pop();
        geometry
            .positive_face_open_fractions
            .extend([(1, 1, 0.), (5, 1, 0.)]);
        assert!(geometry
            .prepare([2; 3], raw, &edges())
            .err()
            .unwrap()
            .contains("isolated"));
    }
}
