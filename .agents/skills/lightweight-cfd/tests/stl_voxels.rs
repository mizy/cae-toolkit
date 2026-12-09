use lightweight_cfd::{voxelize_stl, StlRaster};
type Point = [f32; 3];
type Facet = [Point; 3];

fn cube(lo: Point, hi: Point) -> Vec<Facet> {
    let p: [Point; 8] = std::array::from_fn(|i| {
        std::array::from_fn(|d| if (i >> d) & 1 == 1 { hi[d] } else { lo[d] })
    });
    // Consistent outward winding; each quad is traversed by rays passing
    // exactly through the diagonal shared by the two triangles.
    [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    .into_iter()
    .flat_map(|[a, b, c, d]| [[p[a], p[b], p[c]], [p[a], p[c], p[d]]])
    .collect()
}
fn binary(facets: &[Facet]) -> Vec<u8> {
    let mut b = vec![0u8; 80];
    b[..5].copy_from_slice(b"solid");
    b.extend_from_slice(&(facets.len() as u32).to_le_bytes());
    for f in facets {
        b.extend_from_slice(&[0; 12]);
        for v in f.iter().flatten() {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&[0; 2]);
    }
    b
}
fn ascii(facets: &[Facet]) -> Vec<u8> {
    let mut s = "solid fixture\n".to_string();
    for f in facets {
        s.push_str("facet normal 0 0 0\nouter loop\n");
        for &[x, y, z] in f {
            s.push_str(&format!("vertex {x} {y} {z}\n"));
        }
        s.push_str("endloop\nendfacet\n");
    }
    s.push_str("endsolid fixture\n");
    s.into_bytes()
}
fn vox(data: &[u8]) -> StlRaster {
    voxelize_stl(data, 0.01, 0.001).unwrap()
}
fn occupied(r: &StlRaster, x: u32, y: u32, z: u32) -> bool {
    let i = (z * 40 + y) * 96 + x;
    r.solid_runs
        .iter()
        .any(|&[start, count]| start <= i && i < start + count)
}
#[test]
fn scaled_ascii_binary_and_global_winding_have_the_same_cube_voxels() {
    let f = cube([200., 120., 20.], [240., 160., 60.]); // raw units millimetres
    let mut reversed = f.clone();
    for t in &mut reversed {
        t.swap(1, 2);
    }
    let a = vox(&ascii(&f));
    let b = vox(&binary(&f));
    let c = vox(&binary(&reversed));
    assert_eq!(a.solid_runs, b.solid_runs);
    assert_eq!(a.solid_runs, c.solid_runs);
    assert_eq!(a.solid_cells, 64);
    assert_eq!(a.shell_count, 1);
    assert_eq!(a.triangle_count, 12);
    assert!((a.mesh_volume_m3 - 0.04f64.powi(3)).abs() < 1e-10);
    assert!(a.volume_error_fraction.abs() < 1e-6);
    assert_eq!(a.bounds_m[0][0], 200. * f64::from(0.001f32));
    assert_ne!(a.source_fnv1a64, b.source_fnv1a64);
    for z in 0..8 {
        for y in 0..40 {
            for x in 0..96 {
                assert_eq!(
                    occupied(&a, x, y, z),
                    (20..24).contains(&x) && (12..16).contains(&y) && (2..6).contains(&z)
                );
            }
        }
    }
}
#[test]
fn oblique_tetrahedron_agrees_with_analytic_half_spaces() {
    let a = [200., 120., 20.];
    let b = [240., 120., 20.];
    let c = [200., 160., 20.];
    let d = [200., 120., 60.];
    let r = vox(&binary(&[[a, c, b], [a, b, d], [a, d, c], [b, c, d]]));
    assert!((r.mesh_volume_m3 - 0.04f64.powi(3) / 6.).abs() < 1e-10);
    let mut count = 0;
    for z in 0..8 {
        for y in 0..40 {
            for x in 0..96 {
                let inside = x >= 20 && y >= 12 && z >= 2 && ((x - 20) + (y - 12) + (z - 2)) <= 2;
                count += u32::from(inside);
                assert_eq!(occupied(&r, x, y, z), inside, "cell ({x},{y},{z})");
            }
        }
    }
    assert_eq!(count, 10);
    assert_eq!(r.solid_cells, count);
}
#[test]
fn nested_and_disconnected_shell_volumes_follow_material_parity() {
    let mut f = cube([200., 100., 10.], [260., 160., 70.]);
    // Same winding for cavity and outer boundary is intentional.
    f.extend(cube([220., 120., 30.], [240., 140., 50.]));
    let mut separate = cube([300., 170., 30.], [320., 190., 50.]);
    for t in &mut separate {
        t.swap(1, 2);
    }
    f.extend(separate);
    let r = vox(&binary(&f));
    assert_eq!(r.shell_count, 3);
    assert_eq!(r.solid_cells, 216);
    assert!((r.mesh_volume_m3 - 0.06f64.powi(3)).abs() < 1e-9);
    assert!(!occupied(&r, 22, 12, 3));
    assert!(occupied(&r, 30, 17, 3));
}
#[test]
fn invalid_surfaces_scales_positions_and_unresolved_input_fail() {
    let f = cube([200., 120., 20.], [240., 160., 60.]);
    let check = |facets: &[Facet], needle: &str| {
        let e = voxelize_stl(&binary(facets), 0.01, 0.001).unwrap_err();
        assert!(e.contains(needle), "{e}");
    };
    check(&f[..11], "open STL boundary");
    let mut broken = f.clone();
    broken[0].swap(0, 1);
    check(&broken, "winding");
    let mut degenerate = f.clone();
    degenerate[0][1] = degenerate[0][0];
    check(&degenerate, "degenerate");
    let mut nonmanifold = f.clone();
    nonmanifold.push(f[0]);
    check(&nonmanifold, "non-manifold");
    check(&cube([0., 120., 20.], [40., 160., 60.]), "strictly inside");
    check(
        &cube([1., 120., 20.], [40., 160., 60.]),
        "exterior boundary",
    );
    check(
        &cube([201., 121., 21.], [202., 122., 22.]),
        "zero cell centres",
    );
    let mut nan = f.clone();
    nan[0][2][2] = f32::NAN;
    check(&nan, "finite");
    assert!(voxelize_stl(&binary(&f), 0.01, 0.).is_err());
    assert!(voxelize_stl(&binary(&f), 0.01, 1.).is_err());
    assert!(voxelize_stl(&binary(&f)[..90], 0.01, 0.001).is_err());
    assert!(voxelize_stl(b"solid a\nendsolid a", 0.01, 0.001).is_err());
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn placement_translates_negative_model_origin_without_changing_size_or_hash_contract() {
    use lightweight_cfd::voxelize_stl_centered;
    let negative = binary(&cube([-60., -50., -40.], [-20., -10., 0.]));
    assert!(voxelize_stl(&negative, 0.01, 0.001).is_err());
    let moved = voxelize_stl_centered(&negative, 0.01, 0.001).unwrap();
    let positioned = vox(&binary(&cube([316., 180., 20.], [356., 220., 60.])));
    assert_eq!(moved.solid_runs, positioned.solid_runs);
    assert_eq!(moved.raster_fnv1a64, positioned.raster_fnv1a64);
    assert_eq!(positioned.translation_m, [0.; 3]);
    assert_eq!(positioned.original_bounds_m, positioned.bounds_m);
    for axis in 0..3 {
        let width = moved.bounds_m[1][axis] - moved.bounds_m[0][axis];
        assert!((width - 0.04).abs() < 1e-8);
        for side in 0..2 {
            assert!(
                (moved.original_bounds_m[side][axis] + moved.translation_m[axis]
                    - moved.bounds_m[side][axis])
                    .abs()
                    < 1e-12
            );
        }
    }
    let positive = binary(&cube([200., 120., 20.], [240., 160., 60.]));
    let authored = vox(&positive);
    let centered = voxelize_stl_centered(&positive, 0.01, 0.001).unwrap();
    assert_eq!(authored.source_fnv1a64, centered.source_fnv1a64);
    assert_ne!(authored.raster_fnv1a64, centered.raster_fnv1a64);
    // Independently materialize occupancy and hash one byte per cell.
    let mut fnv = 0xcbf29ce484222325u64;
    for z in 0..8 {
        for y in 0..40 {
            for x in 0..96 {
                fnv = (fnv ^ u64::from(occupied(&centered, x, y, z))).wrapping_mul(0x100000001b3);
            }
        }
    }
    assert_eq!(centered.raster_fnv1a64, format!("fnv1a64-{fnv:016x}"));
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn placement_clamps_with_clearance_and_suggests_usable_spacing_for_large_models() {
    use lightweight_cfd::voxelize_stl_centered;
    let long = binary(&cube([-900., -20., -10.], [-20., 10., 20.]));
    let r = voxelize_stl_centered(&long, 0.01, 0.001).unwrap();
    assert!((r.bounds_m[0][0] - 0.01).abs() < 1e-8);
    assert!((r.bounds_m[1][0] - r.bounds_m[0][0] - 0.88).abs() < 1e-6);
    let thick = binary(&cube([-20., -20., -40.], [20., 20., 40.]));
    let msg = voxelize_stl_centered(&thick, 0.01, 0.001).unwrap_err();
    let recommendation: f32 = msg
        .split_once("minimum cell_size_m = ")
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!((recommendation - 0.08 / 6.).abs() < 1e-6);
    let placed = voxelize_stl_centered(&thick, recommendation, 0.001).unwrap();
    let domain = [96., 40., 8.];
    for (i, n) in domain.into_iter().enumerate() {
        let h = f64::from(recommendation);
        assert!(placed.bounds_m[0][i] + 1e-12 >= h);
        assert!(placed.bounds_m[1][i] <= (n - 1.) * h + 1e-12);
    }
}
