//! structural-solver native core: MSH 2.2 -> linear elastic solve -> binary/JSON out.
//!
//! Usage: structural_solver_native <mesh.msh> <bc.json> <out_prefix>
//!        structural_solver_native --solve-csr <input.bin> <solution.bin>
//!        structural_solver_native --assemble-csr <mesh.msh> <material.json> <stiffness.bin>
//!
//! bc.json: {"material":{"E":...,"nu":...}, "fixes":["x_min"], "loads":[{"face":"x_max","force":[0,0,-100]}]}
//! A material may instead provide a symmetric positive-definite `stiffness_pa`
//! matrix in global engineering Voigt order xx, yy, zz, xy, yz, zx.
//! For CAD faces, `nodal` carries the resolved DOF indices, force vector and loaded node indices.
//! `nodal.prescribed_displacements_m` may override zero displacement at listed fixed DOFs.
//! Outputs: <out_prefix>.u.bin (f64 LE, ndof), <out_prefix>.sigma.bin (f64 LE, n*6),
//!          <out_prefix>.summary.json
use structural_solver_native::{direct, fem, mesh};

use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::Deserialize;

#[derive(Deserialize)]
struct Bc {
    material: Material,
    #[serde(default = "default_backend")]
    backend: String,
    #[serde(default)]
    fixes: Vec<String>,
    #[serde(default)]
    loads: Vec<Load>,
    nodal: Option<NodalBoundary>,
}

#[derive(Deserialize)]
struct NodalBoundary {
    fixed_dofs: HashSet<usize>,
    load_vector: Vec<f64>,
    load_nodes: Vec<usize>,
    #[serde(default)]
    prescribed_displacements_m: Vec<(usize, f64)>,
}

#[derive(Deserialize)]
struct Material {
    #[serde(rename = "E")]
    e: Option<f64>,
    nu: Option<f64>,
    stiffness_pa: Option<[[f64; 6]; 6]>,
}

#[derive(Deserialize)]
struct Load {
    face: String,
    force: [f64; 3],
}

fn default_backend() -> String { "gpu".into() }

fn write_f64(path: &Path, data: &[f64]) -> std::io::Result<()> {
    let mut file = BufWriter::new(std::fs::File::create(path)?);
    for value in data {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()
}

fn elasticity(material: Material) -> Result<[[f64; 6]; 6], &'static str> {
    match material {
        Material { e: Some(e), nu: Some(nu), stiffness_pa: None }
            if e.is_finite() && e > 0.0 && nu > -1.0 && nu < 0.5 => Ok(fem::elasticity_d(e, nu)),
        Material { e: None, nu: None, stiffness_pa: Some(d) } => {
            let symmetric = (0..6).all(|i| (0..6).all(|j| d[i][j].is_finite() && d[i][j] == d[j][i]));
            if symmetric && faer::Mat::from_fn(6, 6, |i, j| d[i][j]).llt(faer::Side::Lower).is_ok() {
                Ok(d)
            } else {
                Err("stiffness_pa must be finite, symmetric and positive definite")
            }
        }
        _ => Err("material requires positive E and valid nu, or stiffness_pa"),
    }
}

fn assemble_file(input: &str, material: &str, output: &str) -> Result<(), String> {
    let mesh = mesh::read_msh22(Path::new(input))?;
    let material = std::fs::read_to_string(material).map_err(|e| e.to_string())?;
    let material = serde_json::from_str(&material).map_err(|e| e.to_string())?;
    let matrix = elasticity(material)?;
    let file = std::fs::File::create(output).map_err(|e| e.to_string())?;
    fem::write_stiffness_csr(&mesh, &matrix, BufWriter::with_capacity(1 << 20, file)).map_err(|e| e.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag, mesh, material, output] = args.as_slice()
        && flag == "--assemble-csr"
    {
        if let Err(error) = assemble_file(mesh, material, output) {
            eprintln!("elastic CSR assembly error: {error}");
            std::process::exit(1);
        }
        return;
    }
    if let [_, flag, input, output] = args.as_slice()
        && flag == "--solve-csr"
    {
        match direct::solve_csr_file(Path::new(input)).and_then(|(solution, algorithm)| {
            write_f64(Path::new(output), &solution).map(|_| algorithm).map_err(|e| e.to_string())
        }) {
            Ok(algorithm) => println!("{algorithm}"),
            Err(error) => {
                eprintln!("CSR solve error: {error}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.len() != 4 {
        eprintln!("usage: {} <mesh.msh> <bc.json> <out_prefix>", args[0]);
        eprintln!("       {} --solve-csr <input.bin> <solution.bin>", args[0]);
        eprintln!("       {} --assemble-csr <mesh.msh> <material.json> <stiffness.bin>", args[0]);
        std::process::exit(2);
    }
    let msh_path = Path::new(&args[1]);
    let bc_path = Path::new(&args[2]);
    let out_prefix = Path::new(&args[3]);

    let t_total = std::time::Instant::now();
    let tm = match mesh::read_msh22(msh_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("mesh error: {e}");
            std::process::exit(1);
        }
    };
    let bc: Bc = match std::fs::read_to_string(bc_path) {
        Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
            eprintln!("bc.json error: {e}");
            std::process::exit(1);
        }),
        Err(e) => {
            eprintln!("bc error: {e}");
            std::process::exit(1);
        }
    };

    let n = tm.nodes.len();
    let (fixed_dofs, load_vector, load_nodes, prescribed) = if let Some(nodal) = bc.nodal {
        let ndof = 3 * n;
        if nodal.load_vector.len() != ndof
            || nodal.load_vector.iter().any(|v| !v.is_finite())
            || nodal.fixed_dofs.is_empty()
            || nodal.fixed_dofs.iter().any(|&i| i >= ndof)
            || (nodal.load_nodes.is_empty() && nodal.prescribed_displacements_m.is_empty())
            || nodal.load_nodes.iter().any(|&i| i >= n)
        {
            eprintln!("nodal boundary does not match the mesh");
            std::process::exit(1);
        }
        let mut seen = HashSet::new();
        if nodal.prescribed_displacements_m.iter().any(|&(dof, value)| {
            !nodal.fixed_dofs.contains(&dof) || !seen.insert(dof) || !value.is_finite()
        }) {
            eprintln!("prescribed displacement requires a unique constrained DOF and a finite value in meters");
            std::process::exit(1);
        }
        (nodal.fixed_dofs, nodal.load_vector, nodal.load_nodes, nodal.prescribed_displacements_m)
    } else {
        let mut fixed_dofs = HashSet::new();
        for f in &bc.fixes {
            match fem::face_nodes(&tm.nodes, f) {
                Ok(idx) => {
                    for &i in &idx {
                        for k in 0..3 {
                            fixed_dofs.insert(3 * i + k);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("fix error: {e}");
                    std::process::exit(1);
                }
            }
        }
        let loads: Vec<(String, [f64; 3])> = bc.loads.iter().map(|l| (l.face.clone(), l.force)).collect();
        let (load_vector, load_nodes) = fem::build_load_vector(n, &loads, &tm.nodes);
        (fixed_dofs, load_vector, load_nodes, Vec::new())
    };
    let fsum = load_vector.chunks_exact(3).fold([0.0f64; 3], |acc, f| {
        [acc[0] + f[0], acc[1] + f[1], acc[2] + f[2]]
    });
    let fmag = (fsum[0].powi(2) + fsum[1].powi(2) + fsum[2].powi(2)).sqrt();

    if !["gpu", "cpu"].contains(&bc.backend.as_str()) { eprintln!("backend must be gpu or cpu"); std::process::exit(2); }
    let d = elasticity(bc.material).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(1);
    });
    let res = fem::solve_with_prescribed(&tm, &d, &fixed_dofs, &load_vector, &prescribed, &bc.backend);

    let (delta, stiffness) = fem::stiffness(&res.u, &load_nodes, &fsum);
    let vm = fem::von_mises(&res.sigma);
    let max_u = (0..n)
        .map(|i| {
            let ux = res.u[3 * i];
            let uy = res.u[3 * i + 1];
            let uz = res.u[3 * i + 2];
            (ux * ux + uy * uy + uz * uz).sqrt()
        })
        .fold(0.0f64, f64::max);
    let max_vm = vm.iter().cloned().fold(0.0f64, f64::max);
    let mean_vm = vm.iter().sum::<f64>() / vm.len() as f64;

    // write binary outputs
    let upath = out_prefix.with_extension("u.bin");
    let spath = out_prefix.with_extension("sigma.bin");
    write_f64(&upath, &res.u).unwrap();
    let mut sflat = Vec::with_capacity(n * 6);
    for s in &res.sigma {
        sflat.extend_from_slice(s);
    }
    write_f64(&spath, &sflat).unwrap();

    let balance_scale = if prescribed.is_empty() {
        fmag
    } else {
        fmag.max(res.prescribed_reactions.iter().map(|(_, force)| force.abs()).sum())
    };
    let summary = serde_json::json!({
        "backend": res.backend,
        "algorithm": res.algorithm,
        "gpu_convergence": res.gpu_convergence.map(|(iterations, relative_residual)| {
            serde_json::json!({"iterations": iterations, "relative_residual": relative_residual})
        }),
        "equilibrium_refinement": res.equilibrium_refinement.map(|refinement| {
            serde_json::json!({
                "steps": refinement.steps,
                "initial_relative_free_residual": refinement.initial_relative_free_residual,
                "final_relative_free_residual": refinement.final_relative_free_residual,
            })
        }),
        "nodes": n,
        "elements": tm.elements.len(),
        "order": tm.order,
        "max_displacement_m": max_u,
        "load_point_delta_m": delta,
        "stiffness_n_per_m": stiffness,
        "max_von_mises_pa": max_vm,
        "mean_von_mises_pa": mean_vm,
        "strain_energy_j": res.strain_energy,
        "reaction_sum_n": res.reaction_sum,
        "prescribed_reactions_n": res.prescribed_reactions,
        "relative_free_residual": res.relative_free_residual,
        "reaction_balance": if balance_scale > 0.0 {
            let rx = res.reaction_sum[0] + fsum[0];
            let ry = res.reaction_sum[1] + fsum[1];
            let rz = res.reaction_sum[2] + fsum[2];
            ((rx * rx + ry * ry + rz * rz).sqrt()) / balance_scale
        } else {
            0.0
        },
        "time_assembly_s": res.time_assembly_s,
        "time_lu_s": res.time_lu_s,
        "time_stress_s": res.time_stress_s,
        "time_total_s": t_total.elapsed().as_secs_f64(),
    });
    let spath2 = out_prefix.with_extension("summary.json");
    std::fs::write(&spath2, serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    println!("OK nodes={n} elems={} order={} delta={delta:.6e} k={stiffness:.6e}",
        tm.elements.len(), tm.order);
}
