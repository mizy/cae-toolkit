// The same source fingerprint follows a case through WebAssembly and native
// replays. It labels the solver inputs to the build, not binary identity.
use std::{env, fs, path::PathBuf};
fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut paths = vec![
        PathBuf::from("Cargo.toml"),
        PathBuf::from("Cargo.lock"),
        PathBuf::from("build.rs"),
    ];
    println!("cargo:rerun-if-changed=src");
    for entry in fs::read_dir(root.join("src")).unwrap() {
        let file = entry.unwrap();
        if file.file_type().unwrap().is_file() {
            paths.push(PathBuf::from("src").join(file.file_name()));
        }
    }
    paths.sort();
    let mut hash = 0xcbf29ce484222325_u64;
    if env::var_os("CARGO_FEATURE_REFINED_VOLUME").is_some() {
        hash ^= 2;
    }
    if env::var_os("CARGO_FEATURE_WIDE_SPAN").is_some() {
        hash ^= 64;
    }
    for path in paths {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.to_str().unwrap().replace('\\', "/");
        let data = fs::read(root.join(path)).unwrap();
        for byte in name
            .bytes()
            .chain([0])
            .chain((data.len() as u64).to_le_bytes())
            .chain(data)
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=LIGHTWEIGHT_CFD_REVISION=fnv1a64-{hash:016x}");
}
