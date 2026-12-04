/// Source and model revision for replay and result provenance on both targets.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub fn solver_revision() -> String {
    env!("LIGHTWEIGHT_CFD_REVISION").to_owned()
}
