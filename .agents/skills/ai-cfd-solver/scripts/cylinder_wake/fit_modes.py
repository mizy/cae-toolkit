"""@entry Fit reduced-order autonomous cylinder dynamics on lan36 using only two CFD trajectories."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cylinder_wake.model import FORMAT, features, geometry_fingerprint


def pick_centers(x, n):
    # Cover the training manifold with a small set of fitted kernel centers.
    centers = x[:1].clone()
    distance = (x - centers[0]).square().sum(-1)
    selected = [0]
    while len(selected) < n:
        j = int(distance.argmax())
        selected.append(j)
        distance = torch.minimum(distance, (x - x[j]).square().sum(-1))
    centers = x[selected]
    for _ in range(12):
        partition = torch.cdist(x, centers).argmin(-1)
        counts = torch.bincount(partition, minlength=n)
        means = (
            torch.zeros_like(centers).index_add_(0, partition, x)
            / counts.clamp_min(1)[:, None]
        )
        centers = torch.where(counts[:, None] > 0, means, centers)
    return centers


def load_data(paths):
    traces, inputs, xyz = [], [], None
    for speed, path in zip((0.8, 1.2), paths, strict=True):
        with np.load(path, allow_pickle=False) as case:
            volume = case["volume"]
            coordinates = case["volume_xyz"]
            if (
                volume.shape != (121, len(coordinates), 4)
                or not np.isclose(case["conditions"][1], speed)
                or not np.isfinite(volume).all()
                or np.count_nonzero(volume[0])
            ):
                raise ValueError(
                    f"Expected the finite-span cylinder trajectory from rest at {speed} m/s"
                )
            traces.append(torch.as_tensor(volume, device="cuda", dtype=torch.float32))
            controls = torch.as_tensor(
                case["controls"], device="cuda", dtype=torch.float64
            )
            inputs.append(
                torch.stack(
                    (
                        torch.full_like(controls[:, 0], (speed - 0.8) * 5),
                        (controls[:, 0] - speed) * 2,
                    ),
                    dim=-1,
                )
            )
            if xyz is not None:
                np.testing.assert_array_equal(xyz, coordinates)
            xyz = coordinates
            times = case["times"]
            dt = float(np.median(np.diff(times)))
            np.testing.assert_allclose(times * 0.14, np.arange(121) * 0.02, atol=1e-6)
    return torch.stack(traces), torch.stack(inputs), xyz, dt


def fit(paths, output):
    truth, controls, xyz, dt = load_data(paths)
    geometry = geometry_fingerprint(paths[0])
    if geometry_fingerprint(paths[1]) != geometry:
        raise ValueError("Cylinder training geometry and grid must match")
    output.mkdir(parents=True, exist_ok=True)
    scale = truth.new_tensor([0.35, 0.085, 0.045, 0.30])
    speeds = truth.new_tensor([0.8, 1.2])
    # The jump at the end of the inlet ramp isolates the acceleration-driven
    # pressure. A linear extrapolation removes slow pressure changes.
    cadence = (controls[:, :, 1] > -0.97 * 2 * speeds[:, None]) & (
        controls[:, :, 1] < -0.03 * 2 * speeds[:, None]
    )
    ramp = torch.cat((torch.zeros_like(cadence[:, :1]), cadence), dim=1)
    endpoints = ramp.sum(1)
    torch.testing.assert_close(
        ramp[:, 1:], torch.arange(120, device="cuda")[None] < endpoints[:, None]
    )
    row = torch.arange(2, device="cuda")
    jump = (
        truth[row, endpoints, :, 3]
        - 2 * truth[row, endpoints + 1, :, 3]
        + truth[row, endpoints + 2, :, 3]
    )
    pattern = (jump / speeds[:, None]).mean(0)
    acceleration = torch.zeros_like(truth[0, 0])
    acceleration[:, 3] = pattern
    coefficients = speeds[:, None].expand(-1, 4).clone()
    coefficients[:, 3] = speeds.square()
    ids = np.array(
        [
            np.linalg.norm(xyz * 0.14 - q, axis=-1).argmin()
            for q in ([0.55, 0.19, 0.045], [0.65, 0.19, 0.045])
        ]
    )
    truth_probe = truth[:, 60:, ids, 1].double()
    # Form the snapshot Gram matrix in spatial chunks, keeping only one dense
    # volume in VRAM. Solve the small temporal eigensystem in double precision.
    truth.sub_(ramp[:, :, None, None] * speeds[:, None, None, None] * acceleration)
    truth.div_(coefficients[:, None, None, :] * scale)
    matrix = truth.reshape(242, -1)
    gram = controls.new_zeros((len(matrix), len(matrix)))
    for block in matrix.split(8192, dim=1):
        block = block.double().contiguous()
        gram.addmm_(block, block.T)
    eigs, vectors = torch.linalg.eigh(gram)
    matrix_energy = gram.diag().mean()
    centered = truth_probe - truth_probe.mean(1, keepdim=True)
    records = []
    best = float("inf")
    checkpoint = None
    for rank in (12, 20, 28):
        v = vectors[:, -rank:].flip(-1)
        singular = eigs[-rank:].flip(0).sqrt()
        # Downweight the smallest modes in state-space distances.
        normalization = singular.clamp_min(singular[0] * 0.035) / len(matrix) ** 0.5
        projection = (normalization / singular)[:, None] * v.T
        decode_basis = (projection.float() @ matrix) * scale.repeat(len(xyz))
        z = (v * (singular / normalization)).reshape(2, 121, rank)
        probe_weights = decode_basis.reshape(rank, len(xyz), 4)[:, ids, 1].double()
        current = z[:, :-1].flatten(0, 1)
        next_z = z[:, 1:].flatten(0, 1)
        control = controls.flatten(0, 1)
        coords = torch.cat((current, control), dim=-1)
        for centers_count in (24, 40, 64, 88):
            centers = pick_centers(coords, centers_count)
            distances = torch.cdist(centers, centers)
            distances.fill_diagonal_(torch.inf)
            neighbor = distances.amin(-1).median()
            for width in neighbor * neighbor.new_tensor([0.80, 1.4, 2.3]):
                for jitter in (0.006, 0.018, 0.035, 0.065):
                    random = torch.Generator(device="cuda").manual_seed(73)
                    delta = (
                        torch.randn(
                            (12, *current.shape),
                            generator=random,
                            device="cuda",
                            dtype=current.dtype,
                        )
                        * jitter
                    )
                    varied = (current[None] + delta).flatten(0, 1)
                    X = features(
                        torch.cat((current, varied)),
                        control.repeat(13, 1),
                        centers,
                        width,
                    )
                    Y = torch.cat((next_z - current, next_z.repeat(12, 1) - varied))
                    for ridge in (1e-5, 1e-3, 0.03):
                        eye = torch.eye(X.shape[-1], device=X.device, dtype=X.dtype)
                        weights = torch.linalg.solve(X.T @ X + ridge * eye, X.T @ Y)
                        state = torch.zeros_like(z[:, 0])
                        sequence = [state]
                        for u in controls.unbind(dim=1):
                            state = state + features(state, u, centers, width) @ weights
                            sequence.append(state)
                        estimate = torch.stack(sequence, dim=1)
                        if not estimate.isfinite().all():
                            continue
                        probe = (estimate[:, 60:] @ probe_weights) * coefficients[
                            :, None, 1:2
                        ]
                        variation = probe - probe.mean(1, keepdim=True)
                        ratio = (
                            variation.square().mean(1) / centered.square().mean(1)
                        ).sqrt()
                        correlation = (variation * centered).mean(1) / (
                            variation.square().mean(1) * centered.square().mean(1)
                        ).sqrt().clamp_min(1e-12)
                        error = ((estimate - z) * normalization).square().sum(
                            -1
                        ).mean() / matrix_energy
                        probe_error = (probe - truth_probe).square().mean() / 0.085**2
                        score = float(
                            error
                            + probe_error
                            + 0.15 * (1 - correlation).mean()
                            + 0.15 * (1 - ratio).square().mean()
                        )
                        result = {
                            "rank": rank,
                            "centers": centers_count,
                            "width": float(width),
                            "jitter": jitter,
                            "ridge": ridge,
                            "score": score,
                            "probe_ratio": ratio.tolist(),
                            "probe_r": correlation.tolist(),
                            "relative_mode_mse": float(error),
                        }
                        records.append(result)
                        if score < best:
                            best = score
                            print(json.dumps(result), flush=True)
                            checkpoint = {
                                "format": FORMAT,
                                "basis": decode_basis.cpu().float(),
                                "weights": weights.cpu().float(),
                                "centers": centers.cpu().float(),
                                "width": width.cpu().float(),
                                "xyz": torch.from_numpy(xyz).float(),
                                "dt": torch.tensor(dt),
                                "scales": scale.cpu().float(),
                                "selection": result,
                                "train_speeds": [0.8, 1.2],
                                "acceleration_pressure": acceleration.cpu().float(),
                                "geometry_sha256": geometry,
                                "inlet_profile": (1 + controls[0, :, 1] / 1.6)
                                .cpu()
                                .float(),
                            }
    if checkpoint is None:
        raise RuntimeError("No finite cylinder rollout was found")
    torch.save(checkpoint, output / "modal-pressure.pt")
    (output / "modal-pressure-sweep.json").write_text(json.dumps(records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train_cases", metavar="TRAIN_NPZ", type=Path, nargs=2)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    fit(args.train_cases, args.output)
