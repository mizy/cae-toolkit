use lightweight_cfd::{
    cut_stl_case, stl_cut_geometry_json, voxelize_stl, voxelize_stl_centered, FlowCase, Geometry,
    MeshSource, Pressure, ReplayCursor, ReplayPlan, Solver, Span, FRAME_FLOATS, FRAME_LIFT, NX, NY,
    NZ, REPLAY_FORMAT,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{env, fs};

#[derive(Clone, Copy, PartialEq)]
enum Output {
    Csv,
    Json,
    Vti,
    Vtr,
    Sections,
}

const USAGE: &str = "lightweight-cfd [steps] [speed] [learned|rbf|baseline] [plane|full]\nlightweight-cfd --case FILE [--steps N] [--json | --sections | --vti | --vtr]\nlightweight-cfd --case VOF.json [--steps N] [--json] [--field OUTPUT.f32]\nlightweight-cfd --case PLANAR.json [--mesh-only | --steps N [--face-fields]]\nlightweight-cfd --stl MESH.stl [--scale-to-m FACTOR] [--center] [--settings CASE.json] [--steps N] [--json | --sections | --vti | --case-only]\nlightweight-cfd --stl MESH.stl --cut-cells --settings DUCT.json [--scale-to-m FACTOR] [--steps N] [--json | --sections | --vtr | --case-only]\nlightweight-cfd --stl-cut-geometry MESH.stl EDGES.json [--scale-to-m FACTOR]\nlightweight-cfd --local-grid MESH.stl CASE.json [--leaves]\nlightweight-cfd --local-mac MESH.stl CASE.json [--steps N | --until-time SECONDS | --steady POLICY.json] [--gaussian-pressure]";

fn load(text: &str, is_replay: bool, steps: Option<u32>) -> Result<ReplayPlan, String> {
    if !is_replay {
        return ReplayPlan::from_case(FlowCase::parse(text)?, steps.unwrap_or(60));
    }
    let plan = ReplayPlan::parse(text)?;
    if steps.is_some_and(|n| n != plan.steps()) {
        return Err("--steps would change the recorded run length".into());
    }
    if let Some(recorded) = plan.solver_revision() {
        let current = lightweight_cfd::solver_revision();
        if recorded != current {
            eprintln!("warning: replay solver revision {recorded} differs from this executable ({current})");
        }
    }
    Ok(plan)
}

fn parse_steps(s: &str) -> Result<u32, String> {
    s.parse().map_err(|_| format!("invalid step count: {s}"))
}

fn import_stl(args: &[String]) -> Result<(FlowCase, u32, Output, bool), String> {
    let path = args.first().ok_or("--stl requires a local STL file")?;
    let mut options = args[1..].iter();
    let mut settings = None;
    let mut center = false;
    let mut cut = false;
    let mut scale = 1.;
    let mut steps = 60;
    let mut output = Output::Csv;
    let mut case_only = false;
    while let Some(arg) = options.next() {
        match arg.as_str() {
            "--center" if !center => center = true,
            "--cut-cells" if !cut => cut = true,
            "--settings" => settings = Some(options.next().ok_or("missing settings file")?),
            "--scale-to-m" => scale = parse_scale(options.next().ok_or("missing scale")?)?,
            "--steps" => steps = parse_steps(options.next().ok_or("missing step count")?)?,
            "--json" if !case_only && output == Output::Csv => output = Output::Json,
            "--sections" if !case_only && output == Output::Csv => output = Output::Sections,
            "--vtr" if !case_only && output == Output::Csv => output = Output::Vtr,
            "--vti" if !case_only && output == Output::Csv => output = Output::Vti,
            "--case-only" if output == Output::Csv => case_only = true,
            _ => return Err(format!("unexpected option {arg}\n{USAGE}")),
        }
    }
    if cut && (center || settings.is_none()) {
        return Err(
            "--cut-cells requires positioned STL coordinates and --settings DUCT.json".into(),
        );
    }
    let mut case = if let Some(p) = settings {
        // Geometry comes from the STL. Validate material and boundary inputs
        // together with the resulting body (e.g. volumetric heat generation).
        let text = fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
        serde_json::from_str::<FlowCase>(&text).map_err(|e| format!("{p}: {e}"))?
    } else {
        FlowCase::default()
    };
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if cut {
        return Ok((cut_stl_case(&bytes, scale, case)?, steps, output, case_only));
    }
    if case.cell_edges_m.is_some() {
        return Err("STL import uses a uniform grid; provide a pre-rasterized voxel case for rectilinear cell edges".into());
    }
    let rasterize = if center {
        voxelize_stl_centered
    } else {
        voxelize_stl
    };
    let mesh = rasterize(&bytes, case.cell_size_m, scale)?;
    case.span = Span::Full;
    case.geometry = Geometry::VoxelBody {
        solid_runs: mesh.solid_runs,
    };
    case.source_mesh = Some(MeshSource {
        source_fnv1a64: mesh.source_fnv1a64,
        raster_fnv1a64: Some(mesh.raster_fnv1a64),
        translation_m: mesh.translation_m,
        original_bounds_m: Some(mesh.original_bounds_m),
        triangle_count: mesh.triangle_count,
        bounds_m: mesh.bounds_m,
        mesh_volume_m3: mesh.mesh_volume_m3,
        cell_size_m: mesh.cell_size_m,
        scale_to_m: mesh.scale_to_m,
    });
    case.validate()?;
    Ok((case, steps, output, case_only))
}

fn parse_scale(value: &str) -> Result<f32, String> {
    value.parse().map_err(|_| "invalid STL scale".into())
}

/// @entry Export geometry independently of the selected solver boundary model.
fn export_stl_cuts(args: &[String]) -> Result<(), String> {
    let (mesh, grid, scale) = match args {
        [mesh, grid] => (mesh, grid, 1.),
        [mesh, grid, option, scale] if option == "--scale-to-m" => {
            (mesh, grid, parse_scale(scale)?)
        }
        _ => {
            return Err(
                "usage: --stl-cut-geometry MESH.stl EDGES.json [--scale-to-m FACTOR]".into(),
            )
        }
    };
    let bytes = fs::read(mesh).map_err(|e| format!("{mesh}: {e}"))?;
    let text = fs::read_to_string(grid).map_err(|e| format!("{grid}: {e}"))?;
    let input: Value = serde_json::from_str(&text).map_err(|e| format!("{grid}: {e}"))?;
    let edges = input.get("cell_edges_m").unwrap_or(&input);
    println!(
        "{}",
        stl_cut_geometry_json(&bytes, scale, &edges.to_string())?
    );
    Ok(())
}

/// @entry Preview the local grid or run the same pressure solver used by WebGPU.
fn run_local_mac(args: &[String]) -> Result<(), String> {
    let (mode, rest) = args.split_first().ok_or(USAGE)?;
    let [mesh, input, options @ ..] = rest else {return Err(USAGE.into());};
    let bytes = fs::read(mesh).map_err(|e| format!("{mesh}: {e}"))?;
    let case = fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    if mode == "--local-grid" {
        let include_leaves = match options {
            [] => false,
            [arg] if arg == "--leaves" => true,
            _ => return Err(USAGE.into()),
        };
        println!("{}",lightweight_cfd::local_grid_preview_json(&bytes,&case,include_leaves)?);
        return Ok(());
    }
    enum LocalRun {
        Steps(u32),
        PhysicalTime(f64),
        Steady(String),
    }
    let (run, gaussian_pressure) = match options {
        [flag, value] | [flag, value, _] => {
            let gaussian = match options.get(2).map(String::as_str) {
                None => false,
                Some("--gaussian-pressure") => true,
                _ => return Err(USAGE.into()),
            };
            let run = match flag.as_str() {
                "--steps" => LocalRun::Steps(parse_steps(value)?),
                "--until-time" => LocalRun::PhysicalTime(value.parse::<f64>()
                    .ok().filter(|t| t.is_finite() && *t > 0.).ok_or("invalid physical output time in seconds")?),
                "--steady" => LocalRun::Steady(fs::read_to_string(value).map_err(|e| format!("{value}: {e}"))?),
                _ => return Err(USAGE.into()),
            };
            (run, gaussian)
        }
        _ => return Err(USAGE.into()),
    };
    if matches!(run, LocalRun::Steps(0)) {return Err("use --local-grid for geometry without any physical steps".into());}
    let clock = std::time::Instant::now();
    let mut plan = lightweight_cfd::LocalMacPlan::prepare(&bytes,&case)?;
    let meshing_s=clock.elapsed().as_secs_f64();
    if gaussian_pressure {
        plan = plan.with_gaussian_pressure()?;
    }
    let prepared_s = clock.elapsed().as_secs_f64();
    pollster::block_on(async {
        let mut solver=plan.start().await?;
        let initialized_s=clock.elapsed().as_secs_f64();
        let mut failure = None;
        match run {
            LocalRun::Steady(policy) => match solver.settle_json(&policy, initialized_s).await {
                Ok(snapshot) => {
                    println!("{snapshot}");
                    eprintln!("accepted {} steps at {:.3} s wall", solver.accepted_steps(), clock.elapsed().as_secs_f64());
                    return Ok(());
                }
                Err(error) => {
                    eprintln!("accepted {} steps at {:.3} s wall", solver.accepted_steps(), clock.elapsed().as_secs_f64());
                    println!("{}", solver.snapshot_json().await?);
                    return Err(error);
                }
            },
            LocalRun::PhysicalTime(time_s) => failure = solver.advance_until(time_s).await.err(),
            LocalRun::Steps(steps) => for step in 1..=steps {
                if let Err(e)=solver.advance().await {
                    eprintln!("accepted {} of {steps} steps",solver.accepted_steps());
                    failure=Some(e);
                    break;
                }
                if step % 64 == 0 {eprintln!("accepted {step} of {steps} steps at {:.3} s wall",clock.elapsed().as_secs_f64());}
            }
        }
        let advanced_s=clock.elapsed().as_secs_f64();
        println!("{}",solver.snapshot_json().await?);
        eprintln!("{}",json!({
            "meshing_s":meshing_s,"gaussian_setup_s":prepared_s-meshing_s,"device_setup_s":initialized_s-prepared_s,
            "advance_with_checks_s":advanced_s-initialized_s,
            "snapshot_and_output_s":clock.elapsed().as_secs_f64()-advanced_s,
            "end_to_end_s":clock.elapsed().as_secs_f64(),"accepted_steps":solver.accepted_steps(),
        }));
        if let Some(e)=failure {Err(e)} else {Ok(())}
    })
}
/// @entry Inspect a planar grid or integrate a planar case from rest.
fn run_planar_case(text: &str, args: &[String]) -> Result<(), String> {
    let mut steps = None;
    let mut steady = None;
    let mut sample_stride = None;
    let mut face_fields = false;
    let mut mesh_only = false;
    let mut json = false;
    let mut options = args.iter();
    while let Some(arg) = options.next() {
        match arg.as_str() {
            "--steps" if steps.is_none() => steps = Some(parse_steps(options.next().ok_or("missing step count")?)?),
            "--sample-stride" if sample_stride.is_none() => {
                let stride = parse_steps(options.next().ok_or("missing planar sample stride")?)?;
                if stride == 0 {
                    return Err("planar sample stride must be positive".into());
                }
                sample_stride = Some(stride);
            }
            "--steady" if steady.is_none() => {
                let path = options.next().ok_or("missing planar steady policy JSON path")?;
                steady = Some(fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?);
            }
            "--json" if !json => json = true,
            "--mesh-only" if !mesh_only => mesh_only = true,
            "--face-fields" if !face_fields => face_fields = true,
            _ => return Err(format!("unsupported planar MAC option {arg}")),
        }
    }
    if sample_stride.is_some() && (steps.is_none() || steady.is_some() || mesh_only) {
        return Err("--sample-stride requires a fixed-step planar run (--steps)".into());
    }
    let plan = lightweight_cfd::PlanarMacPlan::prepare(text)?;
    if mesh_only {
        if steps.is_some() || steady.is_some() || face_fields {
            return Err("--mesh-only cannot be used with --steps, --steady or --face-fields".into());
        }
        println!("{}", plan.grid_json()?);
        return Ok(());
    }
    if steady.is_some() && steps.is_some() {
        return Err("use either --steps or --steady for a planar run".into());
    }
    let steps = steps.unwrap_or(60);
    pollster::block_on(async {
        let mut solver = plan.start().await?;
        if let Some(policy) = steady {
            solver.start_steady(&policy).await?;
            loop {
                match solver.advance_steady_window().await {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(error) => {
                        println!("{}", solver.snapshot_json(face_fields).await?);
                        return Err(error);
                    }
                }
            }
            println!("{}", solver.snapshot_json(face_fields).await?);
            return Ok(());
        }
        if sample_stride.is_some() && steps > 0 {
            println!("{}", solver.snapshot_json(false).await?);
        }
        for step in 1..=steps {
            if let Err(e) = solver.advance().await {
                println!("{}", solver.snapshot_json(face_fields).await?);
                return Err(e);
            }
            if step < steps && sample_stride.is_some_and(|stride| step % stride == 0) {
                println!("{}", solver.snapshot_json(false).await?);
            }
        }
        println!("{}", solver.snapshot_json(face_fields).await?);
        Ok(())
    })
}

/// @entry Dispatch a physical case or an existing single-phase field/replay by its schema.
fn run_case(args: &[String]) -> Result<(), String> {
    let path = args.get(1).ok_or("--case requires a local file")?;
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    #[derive(Deserialize)]
    struct Header {
        format: Option<String>,
        physics: Option<String>,
    }
    let mut is_replay = text.trim_start().starts_with('<');
    if !is_replay {
        let header: Header = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if header.physics.as_deref() == Some("vof") {
            return lightweight_cfd_vof::cli::run(
                serde_json::from_str(&text).map_err(|e| e.to_string())?,
                &args[2..],
            );
        }
        if header.physics.as_deref() == Some("planar_mac") {
            return run_planar_case(&text, &args[2..]);
        }
        is_replay = header.format.is_some();
    }
    let mut options = args[2..].iter();
    let mut steps = None;
    let mut output = Output::Csv;
    while let Some(arg) = options.next() {
        match arg.as_str() {
            "--steps" if steps.is_none() => {
                steps = Some(parse_steps(options.next().ok_or("missing step count")?)?)
            }
            "--json" if output == Output::Csv => output = Output::Json,
            "--sections" if output == Output::Csv => output = Output::Sections,
            "--vtr" if output == Output::Csv => output = Output::Vtr,
            "--vti" if output == Output::Csv => output = Output::Vti,
            _ => return Err(format!("unexpected option {arg}\n{USAGE}")),
        }
    }
    pollster::block_on(execute(load(&text, is_replay, steps)?, output))
}
fn parse_args(args: &[String]) -> Result<(ReplayPlan, Output), String> {
    if args.len() > 4 {
        return Err(USAGE.into());
    }
    let steps = args
        .first()
        .map(|s| parse_steps(s))
        .transpose()?
        .unwrap_or(60);
    let mut case = FlowCase::default();
    if let Some(speed) = args.get(1) {
        case.inlet_speed_m_s = speed.parse().map_err(|_| "invalid inlet speed")?;
    }
    if let Some(p) = args.get(2) {
        case.pressure = match p.as_str() {
            "learned" => Pressure::Learned,
            "rbf" => Pressure::Rbf,
            "baseline" => Pressure::Baseline,
            _ => return Err("unknown pressure mode".into()),
        };
    }
    if let Some(span) = args.get(3) {
        case.span = match span.as_str() {
            "plane" => Span::Plane,
            "full" => Span::Full,
            _ => return Err("unknown span layout".into()),
        };
    }
    Ok((ReplayPlan::from_case(case, steps)?, Output::Csv))
}

async fn execute(run: ReplayPlan, output: Output) -> Result<(), String> {
    let mut solver = Solver::from_case(run.case()).await?;
    let dt = run.case().time_step_s;
    let mut cursor = ReplayCursor::new(run);
    let mut step = 0;
    let mut peak_div = 0f32;
    let mut final_metrics = None;
    let mut pressure_paths = Vec::new();
    let mut last_pressure: Option<String> = None;
    if output == Output::Csv {
        println!("step,time_s,drag_N_per_m,max_div_per_s,sweeps,inlet_m_per_s,lift_N_per_m");
    }
    loop {
        let count = cursor.next_count();
        if count == 0 {
            break;
        }
        let mode = cursor.pressure();
        let speed = cursor.speed();
        solver.select_rbf(mode == Pressure::Rbf)?;
        if output == Output::Json {
            let path = solver.pressure_path_for(mode != Pressure::Baseline, speed);
            if last_pressure.as_ref() != Some(&path) {
                pressure_paths.push(json!({"step":step + 1,"path":path}));
                last_pressure = Some(path);
            }
        }
        let frames = solver
            .advance_batch(speed, 4, mode != Pressure::Baseline, count)
            .await?;
        for f in frames.chunks_exact(FRAME_FLOATS) {
            step += 1;
            peak_div = peak_div.max(f[4]);
            if output == Output::Csv {
                println!(
                    "{step},{:.5},{:.7},{:.6},{},{},{:.7}",
                    step as f32 * dt,
                    f[0],
                    f[4],
                    f[5],
                    f[6],
                    f[FRAME_LIFT]
                );
            }
        }
        if output == Output::Json && step == cursor.plan().steps() {
            let f = &frames[frames.len() - FRAME_FLOATS..];
            final_metrics = Some(json!({"time_s":step as f32*dt, "drag_n_per_m":f[0],
                    "pressure_min_pa":f[1],"pressure_max_pa":f[2],"velocity_max_m_s":f[3],
                    "max_divergence_per_s":f[4],"fine_sweeps":f[5],"inlet_speed_m_s":f[6],"lift_n_per_m":f[FRAME_LIFT]}));
        }
    }
    if matches!(output, Output::Vti | Output::Vtr | Output::Sections) {
        use std::io::Write;
        let field = if output == Output::Sections {
            solver.flow_sections_json(cursor.into_plan()).await?
        } else {
            if (output == Output::Vtr) != cursor.plan().case().cell_edges_m.is_some() {
                return Err("choose --vtr for rectilinear cells or --vti for uniform cells".into());
            }
            solver.field_vti(cursor.into_plan()).await?
        };
        std::io::stdout()
            .lock()
            .write_all(field.as_bytes())
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    if output == Output::Json {
        let flow = solver.flow_metrics();
        let final_flow = if step == 0 {
            Value::Null
        } else {
            json!({"pressure_drop_pa":flow[0],
            "inlet_flow_m2_s":flow[1],"outlet_flow_m2_s":flow[2]})
        };
        let run = cursor.plan();
        let case = run.case();
        let mut report = json!({"format":REPLAY_FORMAT,"solver_revision":lightweight_cfd::solver_revision(),"device":solver.device_description(),"case":case,"steps":step,"changes":run.changes(),
            "batches":run.batches(),"grid_cells":[NX,NY,NZ],"active_depth":if case.span==Span::Full{NZ}else{1},
            "domain_size_m":case.domain_size_m(),
            "raster":case.raster_info(),"dt_s":dt,"final":final_metrics,
            "pressure_paths":pressure_paths,"projection_acceptance":{"metric":"max_abs_discrete_velocity_divergence",
            "tolerance_per_s":solver.divergence_tolerance_per_s(),"comparison":"less_than_or_equal",
            "fallback_steps":solver.pressure_fallback_steps(),
            "max_fractional_volume_imbalance_per_step":case.max_fractional_volume_imbalance_per_step},
            "final_flow":final_flow,"peak_divergence_per_s":peak_div});
        if let Some(check) = solver.initial_flow_audit() {
            report["initial_flow_audit"] = json!(check);
        }
        if step > 0
            && (case.inlet_pressure_pa.is_some()
                || case.wall_flux == lightweight_cfd::WallFlux::Quadratic
                || case.turbulence.is_some()
                || case.turbulent_wall.is_some()
                || case.wind_tunnel.is_some()
                || case.wake_pulse.is_some())
        {
            report["final_flow"]["momentum_transport_number"] =
                json!(solver.momentum_transport_number());
        }
        if let Some(inlet_pa) = case.inlet_pressure_pa {
            report["span_length_m"] = json!(f64::from(case.domain_size_m()[2]));
            report["prescribed_pressure_drop_pa"] =
                json!(f64::from(inlet_pa) - f64::from(case.outlet_pressure_pa));
            if step > 0 {
                let length = f64::from(case.domain_size_m()[2]);
                report["final_flow"]["inlet_flow_m3_s"] = json!(f64::from(flow[1]) * length);
                report["final_flow"]["outlet_flow_m3_s"] = json!(f64::from(flow[2]) * length);
            }
        }
        if let Some(thermal) = &case.thermal {
            report["thermal_reference_temperature_k"] = json!(thermal.initial_temperature_k);
            report["final_thermal"] = Value::Null;
            if step > 0 {
                let m = solver.thermal_metrics();
                let mut thermal_result = json!({
                    "temperature_min_k":m[0],"temperature_max_k":m[1],"outlet_bulk_temperature_k":m[2],
                    "solid_source_w_per_m":m[3],"boundary_conduction_in_w_per_m":m[4],
                    "advection_net_out_w_per_m":m[5],"storage_rate_w_per_m":m[6],"balance_error_w_per_m":m[7], "solid_to_fluid_w_per_m":m[8],"solid_storage_rate_w_per_m":m[9],
                });
                if thermal.melting.is_some() {
                    thermal_result["liquid_fraction_mean"] = json!(m[10]);
                    thermal_result["latent_storage_rate_w_per_m"] = json!(m[11]);
                    if case.is_volumetric() {
                        thermal_result["latent_storage_rate_w"] =
                            json!(f64::from(m[11]) * f64::from(case.domain_size_m()[2]));
                    }
                }
                if let Some(b) = &thermal.buoyancy {
                    // Extrema span the entire thermal domain; this is a conservative
                    // envelope for fluid density variation when solids are present.
                    let max_offset = (m[0] - b.reference_temperature_k)
                        .abs()
                        .max((m[1] - b.reference_temperature_k).abs());
                    thermal_result["boussinesq_domain_density_change_bound"] =
                        json!(max_offset * b.expansion_per_k);
                }
                if case.is_volumetric() {
                    let length = f64::from(case.domain_size_m()[2]);
                    for (key, &v) in [
                        "solid_source_w",
                        "boundary_conduction_in_w",
                        "advection_net_out_w",
                        "storage_rate_w",
                        "balance_error_w",
                        "solid_to_fluid_w",
                        "solid_storage_rate_w",
                    ]
                    .iter()
                    .zip(&m[3..10])
                    {
                        thermal_result[*key] = json!(length * f64::from(v));
                    }
                }
                report["final_thermal"] = thermal_result;
            }
        }
        if case.is_volumetric() && step > 0 {
            let length = f64::from(case.domain_size_m()[2]);
            report["span_length_m"] = json!(length);
            report["final"]["drag_n"] =
                json!(length * report["final"]["drag_n_per_m"].as_f64().unwrap());
            report["final"]["lift_n"] =
                json!(length * report["final"]["lift_n_per_m"].as_f64().unwrap());
            report["final_flow"]["inlet_flow_m3_s"] = json!(length * f64::from(flow[1]));
            report["final_flow"]["outlet_flow_m3_s"] = json!(length * f64::from(flow[2]));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    }
    Ok(())
}

/// @entry Native CSV run or reproducible local JSON case/replay.
fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|a| matches!(a.as_str(), "--local-grid" | "--local-mac")) {
        return run_local_mac(&args);
    }
    if args.first().is_some_and(|a| a == "--stl-cut-geometry") {
        return export_stl_cuts(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "--case") {
        return run_case(&args);
    }
    if args.first().is_some_and(|a| a == "--predicted-case") {
        if args.len() != 3 {
            return Err("usage: --predicted-case TARGET.json PREDICTED_PSI.json".into());
        }
        let target = fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
        let packet = fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
        println!(
            "{}",
            lightweight_cfd::predicted_case_json(&target, &packet)?
        );
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--warm-case") {
        if args.len() != 4 {
            return Err(
                "usage: --warm-case TARGET.json SOURCE_OR_BANK.json reuse|scaled|linear|cubic|rbf"
                    .into(),
            );
        }
        let read = |p: &str| fs::read_to_string(p).map_err(|e| e.to_string());
        println!(
            "{}",
            lightweight_cfd::warm_case_json(&read(&args[1])?, &read(&args[2])?, &args[3])?
        );
        return Ok(());
    }
    if args
        .first()
        .is_some_and(|a| matches!(a.as_str(), "--steady" | "--steady-seed" | "--steady-warm"))
    {
        let warm = args[0] == "--steady-warm";
        let required = if warm { 4 } else { 2 };
        if !(required..=required + 1).contains(&args.len()) {
            return Err("usage: --steady or --steady-seed CASE [POLICY]; --steady-warm TARGET SOURCE_OR_BANK METHOD [POLICY]".into());
        }
        let mut case = fs::read_to_string(&args[1]).map_err(|e| e.to_string())?;
        if warm {
            let bank = fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
            case = lightweight_cfd::warm_case_json(&case, &bank, &args[3])?;
        }
        let settings = args
            .get(required)
            .map(fs::read_to_string)
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        return pollster::block_on(async {
            let mut run = lightweight_cfd::SteadyRun::from_json(&case, &settings).await?;
            while run.status() == "running" {
                if let Err(e) = run.advance().await {
                    println!("{}", run.report_json()?);
                    return Err(e);
                }
            }
            if args[0] == "--steady-seed" && run.status() == "settled" {
                println!("{}", run.seed_case_json().await?);
            } else {
                println!("{}", run.report_json()?);
            }
            if run.status() == "settled" {
                Ok(())
            } else {
                Err("step budget exhausted before settling criteria were met".into())
            }
        });
    }
    if args.first().is_some_and(|a| a == "--particles") {
        if args.len() != 3 {
            return Err("usage: --particles RUN.json CLOUD.json".into());
        }
        println!(
            "{}",
            pollster::block_on(lightweight_cfd::dispersed_run_json(
                &fs::read_to_string(&args[1]).map_err(|e| e.to_string())?,
                &fs::read_to_string(&args[2]).map_err(|e| e.to_string())?
            ))?
        );
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--loading") {
        if args.len() != 3 {
            return Err("usage: --loading RUN.json WINDOW.json".into());
        }
        let result = pollster::block_on(lightweight_cfd::loading_history_json(
            &fs::read_to_string(&args[1]).map_err(|e| e.to_string())?,
            &fs::read_to_string(&args[2]).map_err(|e| e.to_string())?,
        ))?;
        println!("{result}");
        return Ok(());
    }
    if args.first().is_some_and(|a| a == "--sound") {
        if args.len() != 3 {
            return Err("usage: --sound RUN.json OBSERVER.json".into());
        }
        let result = pollster::block_on(lightweight_cfd::axial_sound_json(
            &fs::read_to_string(&args[1]).map_err(|e| e.to_string())?,
            &fs::read_to_string(&args[2]).map_err(|e| e.to_string())?,
        ))?;
        println!("{result}");
        return Ok(());
    }
    if args.len() == 1 && matches!(args[0].as_str(), "--help" | "-h") {
        println!("{USAGE}\nlightweight-cfd --steady CASE.json [POLICY.json]\nlightweight-cfd --steady-seed CASE.json [POLICY.json]\nlightweight-cfd --steady-warm TARGET.json SOURCE_OR_BANK.json METHOD [POLICY.json]\nlightweight-cfd --warm-case TARGET.json SOURCE_OR_BANK.json reuse|scaled|linear|cubic|rbf\nlightweight-cfd --loading RUN.json WINDOW.json\nlightweight-cfd --sound RUN.json OBSERVER.json\nlightweight-cfd --particles RUN.json CLOUD.json");
        return Ok(());
    }
    let (run, output) = if args.first().is_some_and(|arg| arg == "--stl") {
        let (case, steps, output, case_only) = import_stl(&args[1..])?;
        if case_only {
            println!(
                "{}",
                serde_json::to_string_pretty(&case).map_err(|e| e.to_string())?
            );
            return Ok(());
        }
        (ReplayPlan::from_case(case, steps)?, output)
    } else {
        parse_args(&args)?
    };
    pollster::block_on(execute(run, output))
}
