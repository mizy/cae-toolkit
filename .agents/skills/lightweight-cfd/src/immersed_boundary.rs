//! Stationary immersed surfaces. Interpolation and spreading use the same
//! trilinear MAC weights; the transpose is scaled by actual dual-cell volume.
use crate::{FlowCase, Wall, NX, NY, NZ};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImmersedWall {
    pub source_fnv1a64: String,
    /// World-space x, y, z (m) and positive wetted surface area (m²).
    pub markers: Vec<[f32; 4]>,
}

impl ImmersedWall {
    pub(crate) fn validate(&self, case: &FlowCase) -> Result<(), String> {
        let edges = case
            .cell_edges_m
            .as_ref()
            .ok_or("immersed wall requires a rectilinear MAC grid")?;
        let source = case
            .source_mesh
            .as_ref()
            .ok_or("immersed wall requires a registered STL source")?;
        if self.source_fnv1a64 != source.source_fnv1a64 || self.markers.is_empty() {
            return Err("missing surface quadrature or mismatched immersed STL fingerprint".into());
        }
        // Each of three interpolants has at most eight entries addressed by u32.
        if self.markers.len() > u32::MAX as usize / 24 {
            return Err("surface quadrature exceeds GPU address space".into());
        }
        let eps = 1e-5 * case.cell_size_m;
        for &[x, y, z, area] in &self.markers {
            let p = [x, y, z];
            if !area.is_finite()
                || area <= 0.0
                || !p.iter().enumerate().all(|(k, &v)| {
                    v.is_finite()
                        && f64::from(v + eps) >= source.bounds_m[0][k]
                        && f64::from(v - eps) <= source.bounds_m[1][k]
                })
            {
                return Err(
                    "immersed quadrature must have positive area and lie in the STL bounds".into(),
                );
            }
            // The inlet velocity is prescribed; its unknown must not enter
            // the wall interpolation. The outlet face also has a distinct BC.
            if x < edges[0][1] || x > edges[0][NX as usize - 1] {
                return Err("immersed support overlaps an inlet or outlet boundary stencil".into());
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Coupling {
    pub marker_rows: Vec<[u32; 4]>,
    pub marker_entries: Vec<[u32; 2]>,
    pub face_rows: Vec<[u32; 4]>,
    pub face_entries: Vec<[u32; 2]>,
}

// The unknown in cell i is on its positive face along the component axis,
// and at the cell centre along the other two axes. None is a stationary wall.
struct Line(Vec<(f64, Option<u32>)>);

impl Line {
    fn new(edge: &[f32], axis: usize, component: usize, case: &FlowCase) -> Self {
        let n = edge.len() - 1;
        let length = f64::from(edge[n]);
        let normal = axis == component;
        let closed = axis == 1 || (axis == 2 && case.wind_tunnel.is_some());
        let (bottom, top) = if let Some(tunnel) = case.wind_tunnel {
            let walls = if axis == 1 { (tunnel.floor, tunnel.ceiling) } else { (tunnel.sides, tunnel.sides) };
            (walls.0 == crate::TunnelWall::NoSlip, walls.1 == crate::TunnelWall::NoSlip)
        } else {
            (case.wall != Wall::Slip, case.wall == Wall::NoSlip)
        };
        let mut nodes: Vec<_> = (0..n)
            .map(|i| {
                let x = if normal {
                    f64::from(edge[i + 1])
                } else {
                    (f64::from(edge[i]) + f64::from(edge[i + 1])) * 0.5
                };
                let fixed_top = closed && normal && i + 1 == n;
                (x, (!fixed_top).then_some(i as u32))
            })
            .collect();
        if axis == 2 && !closed {
            let first = nodes[0];
            let last = nodes[n - 1];
            nodes.insert(0, (last.0 - length, last.1));
            nodes.push((first.0 + length, first.1));
        } else if closed {
            if normal || bottom {
                nodes.insert(0, (0., None));
            }
            if !normal && top {
                nodes.push((length, None));
            }
        }
        Self(nodes)
    }

    fn weights(&self, x: f32) -> [(Option<u32>, f64); 2] {
        let x = f64::from(x);
        let i = self.0.partition_point(|p| p.0 <= x);
        let lo = self.0[i.saturating_sub(1)];
        let hi = self.0[i.min(self.0.len() - 1)];
        let t = if hi.0 > lo.0 {
            (x - lo.0) / (hi.0 - lo.0)
        } else {
            0.
        };
        [(lo.1, 1. - t), (hi.1, t)]
    }
}

struct Face {
    inverse_volume: f64,
    coverage: f64,
    markers: Vec<[u32; 2]>,
}

impl Coupling {
    /// @entry Pack sparse marker interpolation and its volume-weighted transpose.
    pub fn from_case(case: &FlowCase) -> Result<Option<Self>, String> {
        let Some(wall) = &case.immersed_wall else {
            return Ok(None);
        };
        wall.validate(case)?;
        let edges = case.cell_edges_m.as_ref().unwrap();
        let lines: [[Line; 3]; 3] =
            std::array::from_fn(|k| std::array::from_fn(|d| Line::new(&edges[d], d, k, case)));
        let unit = f64::from(case.cell_size_m);
        let sizes = [NX, NY, NZ];
        let mut result = Self::default();
        let mut faces = BTreeMap::new();
        let mut gains = Vec::with_capacity(3 * wall.markers.len());
        for m in &wall.markers {
            let widths: [f64; 3] = std::array::from_fn(|d| {
                let i = edges[d]
                    .partition_point(|&v| v <= m[d])
                    .saturating_sub(1)
                    .min(edges[d].len() - 2);
                f64::from(case.width(d, i))
            });
            // Area times a local filter width is the marker's effective volume.
            // Use a common dimensionless volume unit for markers and MAC faces.
            let gain = f64::from(m[3]) * widths.iter().product::<f64>().cbrt() / unit.powi(3);
            for k in 0..3 {
                let start = result.marker_entries.len() as u32;
                let row = result.marker_rows.len() as u32;
                for (z, wz) in lines[k][2].weights(m[2]) {
                    for (y, wy) in lines[k][1].weights(m[1]) {
                        for (x, wx) in lines[k][0].weights(m[0]) {
                            let (Some(x), Some(y), Some(z)) = (x, y, z) else {
                                continue;
                            };
                            let weight = (wx * wy * wz) as f32;
                            if weight == 0. {
                                continue;
                            }
                            let id = 4 * (x + NX * (y + NY * z)) + k as u32;
                            let face = faces.entry(id).or_insert_with(|| {
                                let indices = [x, y, z];
                                let mut vol = 1.;
                                for d in 0..3 {
                                    let i = indices[d];
                                    let h = f64::from(case.width(d, i as usize));
                                    let width = if d == k {
                                        0.5 * (h + f64::from(
                                            case.width(d, ((i + 1) % sizes[d]) as usize),
                                        ))
                                    } else {
                                        h
                                    };
                                    vol *= width / unit;
                                }
                                Face {
                                    inverse_volume: vol.recip(),
                                    coverage: 0.,
                                    markers: vec![],
                                }
                            });
                            face.coverage += gain * f64::from(weight) * face.inverse_volume;
                            face.markers.push([row, weight.to_bits()]);
                            result.marker_entries.push([id, weight.to_bits()]);
                        }
                    }
                }
                result
                    .marker_rows
                    .push([start, result.marker_entries.len() as u32, 0, 0]);
                gains.push(gain);
            }
        }
        // J interpolates with nonnegative weights and row sum <=1. Bounding
        // each row sum of M^-1 J^T G J by 1 makes a fixed-wall correction
        // dissipative in the dual-volume kinetic-energy norm, even at corners.
        for (row, gain) in result.marker_rows.iter_mut().zip(gains) {
            let max_coverage = result.marker_entries[row[0] as usize..row[1] as usize]
                .iter()
                .map(|e| faces[&e[0]].coverage)
                .fold(1., f64::max);
            let g = (gain / max_coverage) as f32;
            if !g.is_finite() {
                return Err("nonfinite immersed marker mobility".into());
            }
            row[2] = g.to_bits();
        }
        for (id, mut face) in faces {
            let start = result.face_entries.len() as u32;
            result.face_entries.append(&mut face.markers);
            result.face_rows.push([
                id,
                start,
                result.face_entries.len() as u32,
                (face.inverse_volume as f32).to_bits(),
            ]);
        }
        if result.face_rows.is_empty() {
            return Err("immersed wall has no interior MAC support".into());
        }
        Ok(Some(result))
    }
}
