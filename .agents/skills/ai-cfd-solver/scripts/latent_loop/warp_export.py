"""Export the optional physical-to-computational lookup as a separate ONNX graph."""

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

INVERSE_INPUTS = ("xyz", "first_cdf", "second_cdf", "third_cdf")


class InverseGraph(nn.Module):
    def __init__(self, order, background):
        super().__init__()
        self.order = tuple(order)
        self.restore = tuple(sorted(range(3), key=self.order.__getitem__))
        self.shape = tuple(background[axis] for axis in order)

    @staticmethod
    def coordinate(value, count):
        scaled = value.clamp(0, 1) * count
        cell = scaled.floor().clamp(max=float(count - 1))
        return cell.int(), scaled - cell

    @staticmethod
    def centers(value, count):
        scaled = (value * count - .5).clamp(0, float(count - 1))
        cell = scaled.floor()
        return cell.int(), (cell + 1).clamp(max=float(count - 1)).int(), scaled - cell

    def forward(self, xyz, first_cdf, second_cdf, third_cdf):
        x, y, z = (xyz[:, axis] for axis in self.order)
        nx, ny, nz = self.shape
        ix, tx = self.coordinate(x, nx)
        iy, ty = self.coordinate(y, ny)
        iz, tz = self.coordinate(z, nz)
        ax, bx, fx = self.centers(x, nx)
        ay, by, fy = self.centers(y, ny)
        rows = second_cdf.flatten()
        columns = third_cdf.flatten()
        axy, bxy = ax * (ny + 1) + iy, bx * (ny + 1) + iy
        groups = ny * (nz + 1)
        az0 = ax * groups + ay * (nz + 1) + iz
        az1 = ax * groups + by * (nz + 1) + iz
        bz0 = bx * groups + ay * (nz + 1) + iz
        bz1 = bx * groups + by * (nz + 1) + iz
        u = torch.lerp(first_cdf[ix], first_cdf[ix + 1], tx)
        v = torch.lerp(torch.lerp(rows[axy], rows[axy + 1], ty),
                       torch.lerp(rows[bxy], rows[bxy + 1], ty), fx)
        low = torch.lerp(columns[az0], columns[az0 + 1], tz)
        high = torch.lerp(columns[az1], columns[az1 + 1], tz)
        first = torch.lerp(low, high, fy)
        low = torch.lerp(columns[bz0], columns[bz0 + 1], tz)
        high = torch.lerp(columns[bz1], columns[bz1 + 1], tz)
        second = torch.lerp(low, high, fy)
        output = (u, v, torch.lerp(first, second, fx))
        return torch.stack(tuple(output[axis] for axis in self.restore), dim=-1)


def tables(warp):
    return tuple(torch.as_tensor(table, dtype=torch.float32) for table in warp.mapping.tables)


def pack_tables(folder, warp):
    from latent_loop.export import packed

    return packed(folder, dict(zip(INVERSE_INPUTS[1:], tables(warp), strict=True)))


def export_inverse(model, warp, output):
    from latent_loop.export import file_digest, graph

    path = output / "warp_inverse.onnx"
    xyz = torch.from_numpy(np.random.default_rng(42).random((127, 3)).astype("f4"))
    args = (xyz, *tables(warp))
    graph(InverseGraph(model.warp_order, model.warp_background), args, INVERSE_INPUTS,
          ("uvw",), path, {"xyz": {0: "query_points"}, "uvw": {0: "query_points"}})
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
    physical = xyz.numpy()
    observed, = session.run(None, dict(zip(INVERSE_INPUTS, (value.numpy() for value in args), strict=True)))
    expected = warp.mapping.map(physical)
    np.testing.assert_allclose(observed, expected, atol=3e-6, rtol=3e-6)
    return {"file": path.name, "sha256": file_digest(path), "background": model.warp_background,
            "order": model.warp_order, "inverse_max_abs_cpu": float(abs(observed - expected).max())}
