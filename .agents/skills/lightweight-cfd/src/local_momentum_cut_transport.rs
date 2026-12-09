//! Bounded transverse momentum interpolation on well-supported cut-grid panels.
use super::{Geometry, EXTERIOR};
use crate::local_mesh::{Face, LocalMesh};

const MIN_FLUID_FRACTION: f32 = 0.125;
const MIN_OPEN_FRACTION: f32 = 0.5;

fn interior_cells(face: &Face) -> Option<[usize; 2]> {
    let [lo, hi, _, transition] = face.incidence;
    (lo != EXTERIOR && hi != EXTERIOR && transition == 0).then_some([lo as usize, hi as usize])
}

impl Geometry {
    /// @entry Append one frozen interpolation coordinate per shared momentum edge.
    pub(crate) fn append_cut_transport(&mut self, mesh: &LocalMesh, subgrid_stress: bool) -> u32 {
        let [_, record_start, term_start, _]: [u32; 4] = self.words[..4].try_into().unwrap();
        let terms = &self.words[term_start as usize..];
        let fluid_fraction: Vec<_> = mesh
            .cells
            .iter()
            .map(|cell| {
                cell.center_volume[3] / cell.width_inv_diagonal[..3].iter().product::<f32>()
            })
            .collect();
        let cut: Vec<_> = fluid_fraction
            .iter()
            .map(|&fraction| fraction < 1. - 1e-5)
            .collect();
        let mut near_cut = cut.clone();
        for face in &mesh.faces {
            if let Some([lo, hi]) = interior_cells(face) {
                near_cut[lo] |= cut[hi];
                near_cut[hi] |= cut[lo];
            }
        }
        let supported_face: Vec<_> = mesh
            .faces
            .iter()
            .map(|face| {
                let [lo, hi] = interior_cells(face)?;
                let axis = face.incidence[2] as usize;
                let width = mesh.cells[lo].width_inv_diagonal;
                let full_area = width[(axis + 1) % 3] * width[(axis + 2) % 3];
                (fluid_fraction[lo].min(fluid_fraction[hi]) >= MIN_FLUID_FRACTION
                    && face.measure[0] >= MIN_OPEN_FRACTION * full_area)
                    .then_some(near_cut[lo] || near_cut[hi])
            })
            .collect();
        let face_pair_coordinate = |record: &[u32]| -> Option<f32> {
            let [lo, hi, _, term, term_count, flags]: [u32; 6] = record[..6].try_into().unwrap();
            if lo == EXTERIOR || hi == EXTERIOR || term_count != 1 || flags & 1 != 0 {
                return None;
            }
            let lo = lo as usize;
            let hi = hi as usize;
            let direction = (flags >> 1) as usize;
            let carrier = terms[2 * term as usize] as usize;
            if direction == mesh.faces[lo].incidence[2] as usize {
                return None;
            }
            let near_body = [
                supported_face[lo]?,
                supported_face[hi]?,
                supported_face[carrier]?,
            ];
            if !near_body.contains(&true) {
                return None;
            }
            let start = mesh.faces[lo].center[direction];
            let end = mesh.faces[hi].center[direction];
            let panel = mesh.faces[carrier].center[direction];
            if !(start < panel && panel < end) {
                return None;
            }
            Some((panel - start) / (end - start))
        };
        let coordinates: Vec<_> = self.words[record_start as usize..term_start as usize]
            .chunks_exact(6 + usize::from(subgrid_stress))
            .map(|record| face_pair_coordinate(record).unwrap_or(0.))
            .collect();
        debug_assert_eq!(coordinates.len(), self.edge_count as usize);
        let count = coordinates.iter().filter(|&&value| value > 0.).count() as u32;
        self.words.extend(coordinates.into_iter().map(f32::to_bits));
        count
    }
}
