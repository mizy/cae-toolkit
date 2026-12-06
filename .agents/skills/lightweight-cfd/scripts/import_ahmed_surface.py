"""@entry Register the pinned public Ahmed 25-degree STL in the wind tunnel (metres)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh

SOURCE_SHA256 = "c89ec3e3f4d1e51485e1313e456385a8595cf39f0dbd395cd952887fe8b034b7"
SURFACE = Path(__file__).resolve().parents[1] / "web/samples/ahmed-standard-25.stl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_stl", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.upstream_stl.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("expected the pinned ahmed_25deg_m.stl (see ahmed-source.md)")
    mesh = trimesh.load_mesh(args.upstream_stl, file_type="stl", process=True)
    if not mesh.is_volume or len(mesh.faces) != 28626:
        raise ValueError("expected a closed, oriented Ahmed body including its supports")
    # Upstream x points downstream, z points up. Rotate without reflection,
    # registering the rear, centerline and ground at solver x=3.132, z=.935, y=0.
    mesh.apply_transform(np.array([[1, 0, 0, 2.188], [0, 0, 1, 0],
                                   [0, -1, 0, .935], [0, 0, 0, 1]]))
    np.testing.assert_allclose(mesh.bounds, [[2.088, 0, .7405], [3.132, .338, 1.1295]], atol=1e-6)
    SURFACE.write_bytes(trimesh.exchange.stl.export_stl(mesh))


if __name__ == "__main__":
    main()
