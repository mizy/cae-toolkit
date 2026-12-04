use lightweight_cfd::{FlowCase, ReplayPlan, Solver};

#[test]
fn snapshot_has_to_match_the_accepted_controls_and_batch_boundaries() {
    pollster::block_on(async {
        let case = FlowCase::default();
        let mut solver = Solver::from_case(&case).await.unwrap();
        solver.advance_batch(0.83, 4, true, 4).await.unwrap();
        solver.advance_batch(1.12, 4, false, 4).await.unwrap();
        let input = serde_json::json!({
          "format":"lightweight-cfd-run-v1","case":case,"steps":8,
          "batches":[{"count":4,"repeats":2}],
          "changes":[{"step":1,"inlet_speed_m_s":0.83},{"step":5,"inlet_speed_m_s":1.12,"pressure":"baseline"}]
        });
        let parse = |v: &serde_json::Value| ReplayPlan::parse(&v.to_string()).unwrap();
        let original = solver.field_vti(parse(&input)).await.unwrap();
        let recovered = ReplayPlan::parse(&original).unwrap();
        assert_eq!(
            recovered.solver_revision(),
            Some(lightweight_cfd::solver_revision().as_str())
        );
        let readback = solver.field_vti(recovered).await.unwrap();
        assert!(readback.contains("u_xface_m_s"));
        let mut changed = input.clone();
        changed["changes"][0]["inlet_speed_m_s"] = 0.8.into();
        assert!(solver
            .field_vti(parse(&changed))
            .await
            .unwrap_err()
            .contains("controls or batches"));
        let mut split = input.clone();
        split["batches"] = serde_json::json!([{"count":2,"repeats":4}]);
        assert!(solver.field_vti(parse(&split)).await.is_err());
        solver.select_slice(1).unwrap();
        assert_eq!(solver.field_vti(parse(&input)).await.unwrap(), original);
    });
}

#[test]
fn export_after_failed_pressure_projection_remains_the_last_accepted_field() {
    pollster::block_on(async {
        let case = FlowCase {
            density_kg_m3: 1e37,
            inlet_speed_m_s: 0.0001,
            ..Default::default()
        };
        let mut solver = Solver::from_case(&case).await.unwrap();
        let plan = || ReplayPlan::from_case(case.clone(), 60).unwrap();
        let mut cursor = lightweight_cfd::ReplayCursor::new(plan());
        loop {
            let count = cursor.next_count();
            if count == 0 {
                break;
            }
            solver
                .advance_batch(cursor.speed(), 4, true, count)
                .await
                .unwrap();
        }
        let before = solver.field_vti(plan()).await.unwrap();
        solver.advance_batch(1.5, 4, true, 4).await.unwrap_err();
        assert_eq!(solver.field_vti(plan()).await.unwrap(), before);
    });
}
