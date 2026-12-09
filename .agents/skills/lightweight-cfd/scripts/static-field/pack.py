#!/usr/bin/env python3
"""Pack one window-mean field from a validation_windows run into a read-only workbench sample.

Input : RUN_DIR/run.json and RUN_DIR/window-N.f32 (little-endian f32, [z,y,x,(u,v,w,p)], SI).
Output: web/samples/SAMPLE_ID.json (case, solver_revision, window summary) and SAMPLE_ID.f32.gz.
"""
import argparse, gzip, json, pathlib

SAMPLES = pathlib.Path(__file__).resolve().parents[2] / 'web' / 'samples'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run_dir', type=pathlib.Path)
    ap.add_argument('sample_id')
    ap.add_argument('--window', type=int, default=1)
    ap.add_argument('--out', type=pathlib.Path, default=SAMPLES)
    a = ap.parse_args()
    run = json.loads((a.run_dir / 'run.json').read_text())
    case = run['case']
    nx, ny, nz = case['grid_cells']
    raw = (a.run_dir / f'window-{a.window}.f32').read_bytes()
    if len(raw) != nx * ny * nz * 16:
        raise SystemExit(f'field size {len(raw)} does not match grid {nx}x{ny}x{nz}')
    summary = run['windows'][a.window]
    manifest = {
        'format': 'lightweight-cfd-static-field-v1',
        'solver_revision': run['solver_revision'],
        'case': case,
        'window': {'index': a.window, 'start_step': run['start_step'], 'stride': run['stride'],
                   'samples': run['samples_per_window'], **summary},
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f'{a.sample_id}.json').write_text(json.dumps(manifest, separators=(',', ':')))
    with open(a.out / f'{a.sample_id}.f32.gz', 'wb') as f, gzip.GzipFile(fileobj=f, mode='wb', compresslevel=9, mtime=0) as z:
        z.write(raw)
    print(a.sample_id, 'revision', run['solver_revision'], 'window', a.window, 'end_step', summary['end_step'])


if __name__ == '__main__':
    main()
