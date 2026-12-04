"""@entry Compare every browser ONNX prediction on the held-out fluid cells with native PyTorch."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "ai-cfd-solver/scripts/mac")
)
from predict import predict

root = Path(sys.argv[1])
torch.set_num_threads(1)
rows = []
for c in json.loads((root / "cases.json").read_text()):
    if c["split"] != "test":
        continue
    for name, path in [("parent", Path(sys.argv[2])), ("trained", root / "trained.pt")]:
        _, wet, native = predict(path, root / (c["name"] + ".json"))
        actual = np.fromfile(
            root / (c["name"] + "-" + name + ".parity.f32"), "<f4"
        ).reshape(-1, 4)
        np.testing.assert_allclose(actual, native, atol=2e-4, rtol=5e-5)
        rows.append(
            {
                "case": c["name"],
                "model": name,
                "cells": len(wet),
                "max_component_delta": abs(actual - native).max(axis=0).tolist(),
            }
        )
(root / "parity.json").write_text(json.dumps(rows, indent=2))
