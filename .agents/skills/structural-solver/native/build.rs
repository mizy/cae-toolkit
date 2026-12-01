fn main() {
    println!("cargo:rerun-if-changed=src/accelerate.c");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
    {
        cc::Build::new()
            .file("src/accelerate.c")
            .compile("structural_accelerate");
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
