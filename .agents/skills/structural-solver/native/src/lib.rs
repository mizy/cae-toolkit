#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod accelerate;
pub mod direct;
pub mod fem;
pub mod mesh;
