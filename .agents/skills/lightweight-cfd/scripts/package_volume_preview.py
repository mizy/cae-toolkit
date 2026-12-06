"""@entry Package the same 3D preview, its accepted CFD snapshot and WebGPU runtime as one HTML file."""

import argparse
import base64
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    web = Path(__file__).resolve().parents[1] / "web"
    template = "".join(
        line for line in (web / "volume-preview.html").read_text().splitlines(keepends=True)
        if "data-workbench-style" not in line
    )
    parts = []
    for name, source in [
        ("snapshot", web / "samples/tapered-preview.vti.gz"),
        ("wasm", web / "pkg/lightweight_cfd_bg.wasm"),
    ]:
        data = base64.b64encode(source.read_bytes()).decode("ascii")
        parts.append(
            f'<script type="application/octet-stream" id="embedded-{name}">{data}</script>'
        )
    glue = (
        (web / "pkg/lightweight_cfd.js").read_text().replace("</script", "<\\/script")
    )
    parts.append(
        f'<script type="application/octet-stream" id="embedded-glue">{glue}</script>'
    )
    app = (web / "volume-preview.js").read_text()
    tracer_import = "import { createVolumeTracers, volumeStreamlines, physicalCoordinate } from './volume-tracers.js';"
    if app.count(tracer_import) != 1:
        raise ValueError("Cannot locate the particle integration module")
    app = app.replace(tracer_import, (web / "volume-tracers.js").read_text())
    parts.append(
        '<script type="module">' + app.replace("</script", "<\\/script") + "</script>"
    )
    marker = '<script type="module" src="./volume-preview.js"></script>'
    if template.count(marker) != 1:
        raise ValueError("Cannot locate the preview entry point")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace(marker, "\n".join(parts)))


if __name__ == "__main__":
    main()
