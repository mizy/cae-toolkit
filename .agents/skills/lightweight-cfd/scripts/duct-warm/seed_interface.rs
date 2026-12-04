// Benchmark-only isothermal, uniform-inlet seed exchange in SI units (rho = 1).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Solver {
    pub fn seed_faces(&mut self, values: &[f32]) -> Result<(), String> {
        let cells = (NX * NY * NZ) as usize;
        if values.len() != 4*cells || values.iter().any(|x| !x.is_finite()) {
            return Err("invalid packed MAC seed".into());
        }
        let mut faces = Vec::with_capacity(cells);
        let mut p = Vec::with_capacity(cells);
        for v in values.chunks_exact(4) {
            faces.push([v[0], v[1], v[2], 0.0]);
            p.push(v[3]);
        }
        self.queue.write_buffer(&self.velocity, 0, bytemuck::cast_slice(&faces));
        self.queue.write_buffer(&self.pressure, 0, bytemuck::cast_slice(&p));
        Ok(())
    }
}
