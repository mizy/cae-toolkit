use lightweight_cfd::{axial_sound_json, voxelize_stl, FlowCase, Geometry, Span};
#[cfg(not(feature = "wide-span"))]
use lightweight_cfd::{ReplayPlan, Solver};
use serde_json::{json, Value};

fn tapered_case() -> FlowCase {
    let raster = voxelize_stl(
        include_bytes!("../web/samples/tapered-block-mm.stl"),
        0.01,
        0.001,
    )
    .unwrap();
    FlowCase {
        span: Span::Full,
        geometry: Geometry::VoxelBody {
            solid_runs: raster.solid_runs,
        },
        ..Default::default()
    }
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn old_cases_keep_their_fractional_limit_and_invalid_limits_are_rejected() {
    let legacy = FlowCase::parse(include_str!("../examples/reference-square.json")).unwrap();
    assert_eq!(legacy.max_fractional_volume_imbalance_per_step, 0.0002);
    assert_eq!(legacy.divergence_tolerance_per_s(), 0.08);
    for q in [
        0.,
        -0.01,
        f32::NAN,
        f32::INFINITY,
        f32::from_bits(1),
        f32::MAX,
    ] {
        let case = FlowCase {
            max_fractional_volume_imbalance_per_step: q,
            ..legacy.clone()
        };
        assert!(case.validate().unwrap_err().contains("imbalance"));
    }
    let strict = FlowCase {
        max_fractional_volume_imbalance_per_step: 2e-6,
        ..legacy
    };
    let smaller_dt = FlowCase {
        time_step_s: strict.time_step_s * 0.5,
        ..strict.clone()
    };
    assert_eq!(
        smaller_dt.divergence_tolerance_per_s(),
        2. * strict.divergence_tolerance_per_s()
    );
    assert_eq!(
        FlowCase::parse(&serde_json::to_string(&strict).unwrap()).unwrap(),
        strict
    );
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn tight_residual_projection_advances_through_the_ramp_and_preserves_whole_body_load() {
    pollster::block_on(async {
        let case = FlowCase {
            max_fractional_volume_imbalance_per_step: 2e-7,
            ..tapered_case()
        };
        let mut solver = Solver::from_case(&case).await.unwrap();
        let mut last = Vec::new();
        for _ in 0..8 {
            last = solver.advance_batch(1., 4, true, 8).await.unwrap();
            assert!(last
                .chunks_exact(lightweight_cfd::FRAME_FLOATS)
                .all(|f| f[4] <= case.divergence_tolerance_per_s()));
        }
        // The independent FP64 run gives 0.00839221 N and 0.28930708 Pa at step 64.
        assert!(
            (last[last.len() - lightweight_cfd::FRAME_FLOATS] * 0.08 - 0.00839221).abs() < 0.00001
        );
        assert!((solver.flow_metrics()[0] - 0.289_307_1).abs() < 0.003);
    })
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn impossible_projection_rolls_back_a_previously_accepted_thermal_state() {
    pollster::block_on(async {
        let idle =
            FlowCase::parse(include_str!("../web/samples/stationary-conjugate.json")).unwrap();
        let case = FlowCase {
            thermal: idle.thermal,
            inlet_speed_m_s: 0.,
            max_fractional_volume_imbalance_per_step: 1e-14,
            ..tapered_case()
        };
        let mut solver = Solver::from_case(&case).await.unwrap();
        solver.advance_batch(0., 4, true, 8).await.unwrap();
        let plan = || ReplayPlan::from_case(case.clone(), 8).unwrap();
        let before = solver.field_vti(plan()).await.unwrap();
        let error = solver.advance_batch(1., 4, true, 8).await.unwrap_err();
        assert!(
            error.contains("step 8 was the last accepted step") && error.contains("tolerance"),
            "{error}"
        );
        assert_eq!(solver.field_vti(plan()).await.unwrap(), before);
        solver.advance_batch(0., 4, true, 8).await.unwrap();
    })
}

#[test]
fn cached_load_preserves_measured_projection_and_supports_prior_reports() {
    pollster::block_on(async {
        let case = FlowCase {
            max_fractional_volume_imbalance_per_step: 2e-6,
            ..tapered_case()
        };
        let run = json!({"format":"lightweight-cfd-run-v1","case":case,"steps":80});
        let observer=json!({"first_step":11,"samples":32,"axial_offset_m":100,"sound_speed_m_s":343,"reference_pressure_pa":0.00002}).to_string();
        let raw = axial_sound_json(&run.to_string(), &observer).await.unwrap();
        let fresh: Value = serde_json::from_str(&raw).unwrap();
        let check = &fresh["source_projection"];
        assert!(
            check["peak_divergence_per_s"].as_f64().unwrap()
                <= check["tolerance_per_s"].as_f64().unwrap()
        );
        assert!(check["checked_through_step"].as_u64().unwrap() >= 44);
        let reused: Value =
            serde_json::from_str(&axial_sound_json(&raw, &observer).await.unwrap()).unwrap();
        assert_eq!(&reused["source_projection"], check);
        let mut legacy = fresh.clone();
        legacy.as_object_mut().unwrap().remove("source_projection");
        let prior: Value = serde_json::from_str(
            &axial_sound_json(&legacy.to_string(), &observer)
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(prior["source_projection"].is_null());
        let mut inconsistent = fresh;
        inconsistent["source_run"]["case"]["max_fractional_volume_imbalance_per_step"] =
            json!(0.0002);
        assert!(axial_sound_json(&inconsistent.to_string(), &observer)
            .await
            .unwrap_err()
            .contains("stored projection check"));
    })
}
