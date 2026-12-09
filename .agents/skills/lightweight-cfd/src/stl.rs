//! Rasterize a closed STL boundary on the fixed 3-D MAC grid in physical
//! coordinates. Cells are classified at their centres using x-directed parity
//! rays. Geometry outside the domain and resolved solid boundary cells are
//! rejected. The positioned entry keeps coordinates; the centred entry applies
//! a documented translation. Both preserve geometry scale and axes.
use crate::{NX, NY, NZ};
use serde::Serialize;
use std::collections::HashMap;

pub(super) type Point = [f64; 3];
pub(super) type Facet = [Point; 3];

#[derive(Debug, Serialize)]
pub struct StlRaster {
    /// Contiguous occupied cell runs; index = x + NX * (y + NY * z).
    pub solid_runs: Vec<[u32; 2]>,
    pub solid_cells: u32,
    pub triangle_count: usize,
    pub shell_count: usize,
    pub bounds_m: [[f64; 3]; 2],
    pub original_bounds_m: [[f64; 3]; 2],
    pub translation_m: [f64; 3],
    pub mesh_volume_m3: f64,
    pub raster_volume_m3: f64,
    pub volume_error_fraction: f64,
    pub cell_size_m: f32,
    pub scale_to_m: f32,
    pub source_fnv1a64: String,
    pub raster_fnv1a64: String,
}

fn point_text(words: &mut std::str::SplitWhitespace<'_>) -> Result<Point, String> {
    let mut p = [0.; 3];
    for v in &mut p {
        *v = words
            .next()
            .ok_or("missing STL coordinate")?
            .parse()
            .map_err(|_| "invalid STL coordinate")?;
    }
    Ok(p)
}

fn parse_ascii(bytes: &[u8]) -> Result<Vec<Facet>, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| "invalid binary STL length or ASCII encoding")?;
    let mut lines = text
        .trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty());
    let mut facets = vec![];
    let mut in_solid = false;
    while let Some(line) = lines.next() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("solid") if !in_solid => in_solid = true,
            Some("endsolid") if in_solid => in_solid = false,
            Some("facet") if in_solid && words.next() == Some("normal") => {
                // Normals are advisory; classification and volume use vertices.
                point_text(&mut words)?;
                if words.next().is_some()
                    || !lines
                        .next()
                        .is_some_and(|s| s.split_whitespace().eq(["outer", "loop"]))
                {
                    return Err("invalid ASCII STL facet header".into());
                }
                let mut f = [[0.; 3]; 3];
                for p in &mut f {
                    let mut w = lines
                        .next()
                        .ok_or("truncated STL facet")?
                        .split_whitespace();
                    if w.next() != Some("vertex") {
                        return Err("expected STL vertex".into());
                    }
                    *p = point_text(&mut w)?;
                    if w.next().is_some() {
                        return Err("unexpected data after STL vertex".into());
                    }
                }
                if lines.next() != Some("endloop") || lines.next() != Some("endfacet") {
                    return Err("incomplete ASCII STL facet".into());
                }
                facets.push(f);
            }
            _ => return Err("invalid ASCII STL solid or facet".into()),
        }
    }
    if in_solid {
        return Err("ASCII STL missing endsolid".into());
    }
    Ok(facets)
}

fn parse(bytes: &[u8]) -> Result<Vec<Facet>, String> {
    if let Some(count) = bytes.get(80..84) {
        let n = u32::from_le_bytes(count.try_into().unwrap()) as usize;
        if n.checked_mul(50).and_then(|s| s.checked_add(84)) == Some(bytes.len()) {
            return Ok(bytes[84..]
                .chunks_exact(50)
                .map(|record| {
                    let mut f = [[0.; 3]; 3];
                    for (v, data) in f.iter_mut().flatten().zip(record[12..48].chunks_exact(4)) {
                        *v = f32::from_le_bytes(data.try_into().unwrap()) as f64;
                    }
                    f
                })
                .collect());
        }
    }
    parse_ascii(bytes)
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
pub(super) fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Components(Vec<usize>);
impl Components {
    fn root(&mut self, mut i: usize) -> usize {
        while self.0[i] != i {
            self.0[i] = self.0[self.0[i]];
            i = self.0[i];
        }
        i
    }
    fn join(&mut self, a: usize, b: usize) {
        let x = self.root(a);
        self.0[x] = self.root(b);
    }
}

/// Intersection on the ray parallel to x through (y,z). Orient projected
/// triangles CCW and include exactly one side of any shared projected edge.
/// The determinant is evaluated relative to the same ray, so reversal of an
/// edge negates its result even at a shared diagonal.
fn crossing(f: &Facet, y: f64, z: f64) -> Option<f64> {
    let mut v = *f;
    let det = |a: Point, b: Point| (a[1] - y) * (b[2] - z) - (a[2] - z) * (b[1] - y);
    let normal_x = cross(sub(v[1], v[0]), sub(v[2], v[0]))[0];
    if normal_x == 0. {
        return None;
    }
    if normal_x < 0. {
        v.swap(1, 2);
    }
    let mut area = 0.;
    let mut weighted_x = 0.;
    for i in 0..3 {
        let (a, b) = (v[(i + 1) % 3], v[(i + 2) % 3]);
        let side = det(a, b);
        let inclusive = b[2] > a[2] || (b[2] == a[2] && b[1] < a[1]);
        if side < 0. || (side == 0. && !inclusive) {
            return None;
        }
        area += side;
        weighted_x += side * v[i][0];
    }
    (area > 0.).then(|| weighted_x / area)
}

fn bounds_extend(bounds: &mut [Point; 2], v: Point) {
    for (i, value) in v.into_iter().enumerate() {
        bounds[0][i] = bounds[0][i].min(value);
        bounds[1][i] = bounds[1][i].max(value);
    }
}
fn empty_bounds() -> [Point; 2] {
    [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]]
}

struct Shell {
    facets: Vec<usize>,
    bounds: [Point; 2],
    signed_volume: f64,
}

struct MeshAudit {
    volume_m3: f64,
    shell_count: usize,
    reversed_facets: Vec<usize>,
    neighbors: Vec<[usize; 3]>,
}

/// Require two oppositely directed triangles per edge, even when multiple
/// solids were supplied. Sum enclosed shell volumes with nesting parity so
/// disconnected solids and internal cavities may use independently reversed winding.
fn audit(facets: &[Facet], cut: bool) -> Result<MeshAudit, String> {
    let mut components = Components((0..facets.len()).collect());
    let mut points = HashMap::<[u64; 3], usize>::new();
    let mut edges = HashMap::<[usize; 2], (usize, usize, usize, bool)>::new();
    let mut neighbors = if cut {
        vec![[usize::MAX; 3]; facets.len()]
    } else {
        Vec::new()
    };
    for (idx, f) in facets.iter().enumerate() {
        let n = cross(sub(f[1], f[0]), sub(f[2], f[0]));
        if dot(n, n) == 0. {
            return Err(format!("degenerate STL triangle {idx}"));
        }
        let ids = f.map(|p| {
            let key = p.map(|v| if v == 0. { 0 } else { v.to_bits() });
            let next = points.len();
            *points.entry(key).or_insert(next)
        });
        for i in 0..3 {
            let (a, b) = (ids[i], ids[(i + 1) % 3]);
            let e = edges
                .entry([a.min(b), a.max(b)])
                .or_insert((idx, 0, i, a < b));
            e.1 += 1;
            if e.1 > 2 {
                return Err("non-manifold STL edge shared by more than two facets".into());
            }
            if e.1 == 2 {
                if e.3 == (a < b) {
                    return Err("inconsistent STL winding at a shared edge".into());
                }
                components.join(e.0, idx);
                if cut {
                    neighbors[e.0][e.2] = idx;
                    neighbors[idx][i] = e.0;
                }
            }
        }
    }
    let open = edges.values().filter(|e| e.1 != 2).count();
    if open != 0 {
        return Err(format!("open STL boundary: {open} unmatched edges"));
    }
    let mut shells = HashMap::<usize, Shell>::new();
    for (i, f) in facets.iter().enumerate() {
        let s = shells.entry(components.root(i)).or_insert_with(|| Shell {
            facets: vec![],
            bounds: empty_bounds(),
            signed_volume: 0.,
        });
        s.facets.push(i);
        for &v in f {
            bounds_extend(&mut s.bounds, v);
        }
        let origin = facets[s.facets[0]][0];
        s.signed_volume += dot(
            sub(f[0], origin),
            cross(sub(f[1], origin), sub(f[2], origin)),
        ) / 6.;
    }
    let mut shells: Vec<_> = shells.into_values().collect();
    shells.sort_by_key(|s| s.facets[0]);
    let mut volume = 0.;
    let mut reversed_facets = Vec::new();
    for s in &shells {
        if s.signed_volume == 0. {
            return Err("closed STL shell has zero signed volume".into());
        }
        let f = facets[s.facets[0]];
        let probe: Point = std::array::from_fn(|i| (f[0][i] + f[1][i] + f[2][i]) / 3.);
        let containing = shells
            .iter()
            .filter(|other| {
                if s.facets[0] == other.facets[0]
                    || !(0..3).all(|i| {
                        other.bounds[0][i] <= s.bounds[0][i] && s.bounds[1][i] <= other.bounds[1][i]
                    })
                {
                    return false;
                }
                other
                    .facets
                    .iter()
                    .filter_map(|&j| crossing(&facets[j], probe[1], probe[2]))
                    .filter(|x| *x > probe[0])
                    .count()
                    % 2
                    == 1
            })
            .count();
        let exterior = containing % 2 == 0;
        volume += if exterior {
            s.signed_volume.abs()
        } else {
            -s.signed_volume.abs()
        };
        if cut && exterior != (s.signed_volume > 0.) {
            reversed_facets.extend_from_slice(&s.facets);
        }
    }
    if volume <= 0. || !volume.is_finite() {
        return Err("invalid material volume from STL shells".into());
    }
    Ok(MeshAudit {
        volume_m3: volume,
        shell_count: shells.len(),
        reversed_facets,
        neighbors,
    })
}

fn scaled_facets(bytes: &[u8], scale_to_m: f32) -> Result<(Vec<Facet>, [Point; 2]), String> {
    let mut facets = parse(bytes)?;
    if facets.is_empty() {
        return Err("STL contains no triangles".into());
    }
    let mut bounds = empty_bounds();
    for point in facets.iter_mut().flatten() {
        for coordinate in point.iter_mut() {
            *coordinate *= f64::from(scale_to_m);
            if !coordinate.is_finite() {
                return Err("STL coordinates must be finite after unit conversion".into());
            }
        }
        bounds_extend(&mut bounds, *point);
    }
    Ok((facets, bounds))
}

pub(super) struct CutSurface {
    pub facets: Vec<Facet>,
    pub neighbors: Vec<[usize; 3]>,
    pub bounds_m: [Point; 2],
    pub volume_m3: f64,
    pub shell_count: usize,
}

/// The signed integrals require outward material normals, including the
/// inward-oriented surfaces of cavities. Legacy parity rasterization accepts
/// the same meshes without changing their triangle order or bounds.
pub(super) fn oriented_cut_surface(bytes: &[u8], scale_to_m: f32) -> Result<CutSurface, String> {
    if !(scale_to_m > 0. && scale_to_m.is_finite()) {
        return Err("STL scale_to_m must be finite and positive".into());
    }
    let (mut facets, bounds_m) = scaled_facets(bytes, scale_to_m)?;
    let mut audit = audit(&facets, true)?;
    for i in audit.reversed_facets {
        facets[i].swap(1, 2);
        audit.neighbors[i].swap(0, 2);
    }
    Ok(CutSurface {
        facets,
        neighbors: audit.neighbors,
        bounds_m,
        volume_m3: audit.volume_m3,
        shell_count: audit.shell_count,
    })
}

fn row_range(lo: f64, hi: f64, h: f64, n: u32) -> std::ops::Range<u32> {
    let start = (lo / h - 0.5).ceil().clamp(0., n as f64) as u32;
    let end = (1. + (hi / h - 0.5).floor()).clamp(0., n as f64) as u32;
    start..end
}

/// @entry Import local STL facets into physical-domain centre occupancy on the
/// NX × NY × NZ lattice. Requires oriented, edge-watertight, non-intersecting
/// shells. Self-intersections are not exhaustively audited by the edge check.
pub fn voxelize_stl(bytes: &[u8], cell_size_m: f32, scale_to_m: f32) -> Result<StlRaster, String> {
    voxelize(bytes, cell_size_m, scale_to_m, false)
}

/// @entry Translate the original unit-scaled geometry to the tunnel interior.
/// Place its centre at 35% along x and midway along y and z, clamped to leave
/// one cell of clearance on each side. The original scale and axes are retained.
pub fn voxelize_stl_centered(
    bytes: &[u8],
    cell_size_m: f32,
    scale_to_m: f32,
) -> Result<StlRaster, String> {
    voxelize(bytes, cell_size_m, scale_to_m, true)
}

fn voxelize(
    bytes: &[u8],
    cell_size_m: f32,
    scale_to_m: f32,
    centered: bool,
) -> Result<StlRaster, String> {
    if !cell_size_m.is_normal() || cell_size_m <= 0. || !scale_to_m.is_finite() || scale_to_m <= 0.
    {
        return Err("STL cell_size_m and scale_to_m must be finite and positive".into());
    }
    let (mut facets, original_bounds) = scaled_facets(bytes, scale_to_m)?;
    let h = f64::from(cell_size_m);
    let dims = [NX, NY, NZ];
    let size: Point = std::array::from_fn(|i| original_bounds[1][i] - original_bounds[0][i]);
    let mut translation = [0.; 3];
    let mut bounds = original_bounds;
    if centered {
        let min_h = (0..3)
            .map(|i| size[i] / f64::from(dims[i] - 2))
            .fold(0., f64::max);
        if h < min_h {
            let mut recommended = min_h as f32;
            if f64::from(recommended) < min_h {
                recommended = recommended.next_up();
            }
            if !recommended.is_finite() {
                return Err(
                    "STL size exceeds the maximum domain representable by cell_size_m".into(),
                );
            }
            return Err(format!("STL exceeds tunnel interior with one-cell clearance; minimum cell_size_m = {recommended} m for this physical size"));
        }
        let centre_fraction = [0.35, 0.5, 0.5];
        for i in 0..3 {
            let extent = f64::from(dims[i]) * h;
            let target_min = (centre_fraction[i] * extent - 0.5 * size[i])
                .clamp(h, (extent - size[i] - h).max(h));
            translation[i] = target_min - original_bounds[0][i];
            bounds[0][i] = target_min;
            bounds[1][i] = target_min + size[i];
        }
        // Subtract the source origin before adding the (nearby) model-space
        // target; this retains local detail on far-from-origin source meshes.
        for f in &mut facets {
            for p in f {
                for i in 0..3 {
                    p[i] = (p[i] - original_bounds[0][i]) + bounds[0][i];
                }
            }
        }
    } else if (0..3).any(|i| bounds[0][i] <= 0. || bounds[1][i] >= f64::from(dims[i]) * h) {
        return Err("STL must be finite and lie strictly inside the physical domain; coordinates are used after scale_to_m".into());
    }
    let mesh_audit = audit(&facets, false)?;
    let volume = mesh_audit.volume_m3;
    let mut rows = vec![Vec::new(); (NY * NZ) as usize];
    for f in &facets {
        let mut bb = empty_bounds();
        for &p in f {
            bounds_extend(&mut bb, p);
        }
        let ys = row_range(bb[0][1], bb[1][1], h, NY);
        for iz in row_range(bb[0][2], bb[1][2], h, NZ) {
            let z = (f64::from(iz) + 0.5) * h;
            for iy in ys.clone() {
                if let Some(x) = crossing(f, (f64::from(iy) + 0.5) * h, z) {
                    rows[(iz * NY + iy) as usize].push(x);
                }
            }
        }
    }
    let mut runs: Vec<[u32; 2]> = Vec::new();
    let mut count = 0;
    for (row, hits) in rows.iter_mut().enumerate() {
        hits.sort_by(f64::total_cmp);
        if hits.len() % 2 != 0 {
            return Err(format!("ambiguous STL intersection parity at yz row {row}"));
        }
        let row = row as u32;
        let mut pair = hits.chunks_exact(2);
        for interval in &mut pair {
            let start = (interval[0] / h - 0.5).ceil().clamp(0., NX as f64) as u32;
            let end = (interval[1] / h - 0.5).ceil().clamp(0., NX as f64) as u32;
            if end <= start {
                continue;
            }
            if start == 0
                || end == NX
                || row.is_multiple_of(NY)
                || row % NY == NY - 1
                || row / NY == 0
                || row / NY == NZ - 1
            {
                return Err(
                    "STL occupancy touches an exterior boundary; leave one fluid cell on each side"
                        .into(),
                );
            }
            let i = row * NX + start;
            let length = end - start;
            if let Some(last) = runs.last_mut().filter(|r| r[0] + r[1] == i) {
                last[1] += length;
            } else {
                runs.push([i, length]);
            }
            count += length;
        }
    }
    if count == 0 {
        return Err("STL occupies zero cell centres at this resolution".into());
    }
    let raster_volume = f64::from(count) * h.powi(3);
    let fingerprint = bytes.iter().fold(0xcbf29ce484222325u64, |hash, b| {
        (hash ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    let mut occupancy = vec![0u8; (NX * NY * NZ) as usize];
    for &[start, len] in &runs {
        occupancy[start as usize..(start + len) as usize].fill(1);
    }
    let raster_fnv1a64 = crate::case::mask_fingerprint(occupancy);
    Ok(StlRaster {
        solid_runs: runs,
        solid_cells: count,
        triangle_count: facets.len(),
        shell_count: mesh_audit.shell_count,
        bounds_m: bounds,
        original_bounds_m: original_bounds,
        translation_m: translation,
        raster_fnv1a64,
        mesh_volume_m3: volume,
        raster_volume_m3: raster_volume,
        volume_error_fraction: (raster_volume - volume) / volume,
        cell_size_m,
        scale_to_m,
        source_fnv1a64: format!("fnv1a64-{fingerprint:016x}"),
    })
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn stl_raster_json(
    bytes: &[u8],
    cell_size_m: f32,
    scale_to_m: f32,
) -> Result<String, wasm_bindgen::JsValue> {
    let r = voxelize_stl(bytes, cell_size_m, scale_to_m)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e))?;
    serde_json::to_string(&r).map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn stl_raster_centered_json(
    bytes: &[u8],
    cell_size_m: f32,
    scale_to_m: f32,
) -> Result<String, wasm_bindgen::JsValue> {
    let r = voxelize_stl_centered(bytes, cell_size_m, scale_to_m)
        .map_err(|e| wasm_bindgen::JsValue::from_str(&e))?;
    serde_json::to_string(&r).map_err(|e| wasm_bindgen::JsValue::from_str(&e.to_string()))
}
