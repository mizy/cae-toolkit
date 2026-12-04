"""@entry Build isolated 10 and 20 mm WebGPU experiment modules from production sources."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

here = Path(__file__).resolve().parent
crate = here.parents[1]
sys.path.insert(0, str(crate / "scripts"))
import train_volume_pressure as table

out = Path(sys.argv[1]).resolve()
native = "--native" in sys.argv[2:]
steady = native or "--steady" in sys.argv[2:]
for coarse in ((False,) if native or "--full-only" in sys.argv[2:] else (False, True)):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for src in ("build.rs", "Cargo.toml", "Cargo.lock"):
            shutil.copy(crate / src, root / src)
        shutil.copytree(crate / "src", root / "src")
        shutil.copytree(crate / "vof", root / "vof", ignore=shutil.ignore_patterns("target"))
        lib = root / "src/lib.rs"
        code = lib.read_text() + "\n" + (here / "seed_interface.rs").read_text()
        if steady:
            ramp = "let inlet = speed * (step as f32 / (60 * GRID_FACTOR) as f32).min(1.);"
            assert code.count(ramp) == 1
            code = code.replace(ramp, "let inlet = speed;")
            code = code.replace("display_inlet: 0.,", "display_inlet: case.inlet_speed_m_s,")
        if coarse:
            for old, new in [("96 * GRID_FACTOR;", "48 * GRID_FACTOR;"),
                             ("40 * GRID_FACTOR;", "20 * GRID_FACTOR;"),
                             ("    8 * GRID_FACTOR\n", "    4 * GRID_FACTOR\n"),
                             ("BLOCK:u32=8u*", "BLOCK:u32=4u*"),
                             ("(8 * GRID_FACTOR)", "(4 * GRID_FACTOR)")]:
                assert old in code, old
                code = code.replace(old, new)
            table.NX, table.NY, table.NZ, table.BLOCK = 48, 20, 4, 4
            table.Y, table.X = np.indices((20, 48))
            table.GROUP = (table.X // 4 + 12 * (table.Y // 4)).ravel()
            mat = table.coarse_matrix(np.zeros((4,20,48),bool), table.prolongation())
            np.linalg.inv(mat).astype("<f4").tofile(root/"src/volume_coarse.f32")
        lib.write_text(code)
        if native:
            # Reuse this experiment's seed exchange before the production steady monitor anchors its first window.
            marker = '#[cfg(target_arch = "wasm32")]\n#[wasm_bindgen::prelude::wasm_bindgen]\nimpl Solver {\n    pub fn seed_faces'
            assert code.count(marker)==1
            lib.write_text(code.replace(marker,"impl Solver {\n    pub fn seed_faces"))
            gate=root/"src/steady.rs"
            src=gate.read_text()
            start='pub async fn from_json(case: &str, settings: &str) -> Result<SteadyRun, String> {'
            owner='let mut solver = Solver::from_case(&case).await?;'
            assert src.count(start)==1 and src.count(owner)==1
            src=src.replace(start,start+'\nSelf::from_native_seed(case,settings,None).await\n}\n'
                            +'pub async fn from_native_seed(case:&str,settings:&str,seed:Option<&[f32]>) -> Result<SteadyRun,String> {')
            gate.write_text(src.replace(owner,owner+'\nif let Some(v)=seed {solver.seed_faces(v)?;}'))
            (root/"examples").mkdir()
            shutil.copy(here.parent/"field-feedback/native.rs",root/"examples/feedback_native.rs")
            subprocess.run(["cargo","build","--release","--example","feedback_native"],cwd=root,check=True,
                           env={**os.environ,"CARGO_TARGET_DIR":str(crate/"target")})
            out.mkdir(parents=True,exist_ok=True)
            shutil.copy(crate/"target/release/examples/feedback_native",out/"feedback_native")
            continue
        # Reuse the normal readback once to export actual staggered coarse faces.
        field = root / "src/field_export.rs"
        field.write_text(field.read_text() + '''
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Solver {
    pub async fn accepted_faces(&self) -> Result<Vec<f32>, String> {
        let raw = self.field_readback(NZ as usize).await?;
        let (vel, p) = raw.split_at((NX*NY*NZ*4) as usize);
        let mut values = vel.to_vec();
        for (face, pressure) in values.chunks_exact_mut(4).zip(p) { face[3] = *pressure; }
        Ok(values)
    }
}
''')
        subprocess.run(["wasm-pack","build","--target","web","--release","--out-dir",
                        str(out/(("half" if coarse else "full") + ("-steady" if steady else ""))), "--no-opt"],
                       cwd=root,check=True,env={**os.environ,"CARGO_TARGET_DIR":str(crate/"target")})
