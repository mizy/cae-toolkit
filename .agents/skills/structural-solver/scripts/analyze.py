#!/usr/bin/env python3
"""Analyze a structural model with force cases or a prescribed displacement path."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, nargs='?', help='JSON containing model and conditions')
    parser.add_argument('--model', type=Path, help='closed STL, single-solid STEP or ASCII Gmsh MSH 2.2 file')
    parser.add_argument('--conditions', type=Path, help='physical conditions JSON for --model')
    parser.add_argument('--units', choices=['m','mm'], help='required geometry or mesh-size units for --model')
    parser.add_argument('--mesh-size', type=float, help='target mesh size for a local STEP model')
    parser.add_argument('--backend', choices=['auto','gpu','cpu'], default='auto')
    parser.add_argument('--accelerate-library', type=Path, help='local sparse factorization library for displacement_path')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.model:
        if args.input or not args.conditions or not args.units:
            parser.error('--model requires --conditions and --units, without positional input JSON')
    elif not args.input or args.conditions or args.units or args.mesh_size is not None:
        parser.error('supply input.json, or use --model with --conditions and --units')
    try:
        step_path = mesh_path = None
        if args.model:
            suffix = args.model.suffix.lower()
            model = {'units': args.units, 'name': args.model.name}
            if suffix in ('.step', '.stp'):
                model.update(geometry='step', mesh_size=args.mesh_size)
                step_path = args.model
            elif suffix == '.stl':
                if args.mesh_size is not None:
                    raise ValueError('--mesh-size is used with STEP models')
                if args.model.stat().st_size > 10 * 1024 * 1024:
                    raise ValueError('STL file must be at most 10 MB')
                model.update(geometry='stl', stl_base64=base64.b64encode(args.model.read_bytes()).decode())
            elif suffix == '.msh':
                if args.mesh_size is not None:
                    raise ValueError('--mesh-size is used with STEP models')
                model["geometry"] = "msh"
                mesh_path = args.model
            else:
                raise ValueError('--model requires a closed STL, single-solid STEP or ASCII Gmsh MSH 2.2 file')
            request = {'model': model, 'conditions': json.loads(args.conditions.read_text())}
        else:
            request = json.loads(args.input.read_text())
        conditions = request['conditions']
        if 'displacement_path' in conditions:
            if args.backend == 'gpu':
                raise ValueError('displacement_path uses CPU tangent solves; choose auto or cpu')
            from native_solver import ACCELERATE_LIBRARY
            from serve_web import prepare_displacement_path

            library = args.accelerate_library
            if library is not None and not library.is_file():
                raise ValueError(f'Accelerate library does not exist: {library}')
            if library is None and sys.platform == 'darwin' and ACCELERATE_LIBRARY.is_file():
                library = ACCELERATE_LIBRARY
            report = prepare_displacement_path(request['model'], conditions, step_path=step_path,
                                               mesh_path=mesh_path, accelerate_library=library)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.structural-report-', dir=args.output.parent) as folder:
                pending = Path(folder) / 'report.json'
                pending.write_text(json.dumps(report, allow_nan=False), encoding='utf-8')
                pending.replace(args.output)
            if not report['converged']:
                parser.exit(1, f"Displacement path stopped at scale {report['solution_scale']:g}. "
                               f"Last equilibrium saved to {args.output}\n")
            steps = report['steps']
            largest = max(step['relativeResidual'] for step in steps)
            refactors = sum(step['symbolic_refactors'] for step in steps)
            print(f"Displacement path solved {len(steps) - 1} increments, maximum residual {largest:.4g}, "
                  f"{refactors} symbolic refactors")
            return
        if args.accelerate_library is not None:
            raise ValueError('--accelerate-library applies to displacement_path')
        batch_requested = 'load_cases' in conditions
        if batch_requested and args.backend == 'gpu':
            raise ValueError('load_cases uses a shared CPU direct factorization; choose auto or cpu')
        from serve_web import prepare_case, prepare_load_cases

        if batch_requested:
            batch = prepare_load_cases(request['model'], conditions, step_path=step_path, mesh_path=mesh_path)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(batch, allow_nan=False))
            largest = max(case['relativeResidual'] for case in batch['cases'])
            print(f"{batch['metadata']['reference_solver']} solved {len(batch['cases'])} load cases, "
                  f"maximum residual {largest:.4g}")
            return
        case = prepare_case(request['model'], conditions, cpu_only=args.backend == 'cpu',
                            step_path=step_path, mesh_path=mesh_path)
        result = case.get('cpu_result')
        if result is None:
            if getattr(sys, 'frozen', False):
                binary = Path(sys._MEIPASS) / 'structural-equations'
            else:
                binary = Path(__file__).resolve().parents[1] / 'core/target/release/structural-equations'
            with tempfile.TemporaryDirectory(prefix='structural-equations-') as folder:
                path = Path(folder) / 'case.json'
                path.write_text(json.dumps(case))
                run = subprocess.run([str(binary),str(path),args.backend], capture_output=True, text=True)
                if run.returncode:
                    raise RuntimeError(run.stderr.strip() or 'Equation solve failed')
                result = json.loads(run.stdout)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'model':case['model'],'conditions':case['conditions'],
            'coordinates':case['coordinates'],'metadata':case['metadata'],**result}, allow_nan=False))
        print(f"{result['backend']}: residual={result['relativeResidual']:.4g}, iterations={result['iterations']}")
        if result.get('fallbackReason'):
            print(f"CPU fallback: {result['fallbackReason']}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
