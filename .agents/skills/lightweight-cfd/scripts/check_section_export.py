"""Check every reported opening against independent connected components and VTI MAC fluxes."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_field_export import read_field
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def check(report, field):
    meta, arrays = read_field(field)
    assert report["case"] == meta["run"]["case"]
    assert (
        report["steps"] == meta["step"]
        and report["solver_revision"] == meta["solver_revision"]
    )
    assert report["accepted_batches_fnv1a64"] == meta["accepted_batches_fnv1a64"]
    solid = arrays["solid_mask"].astype(bool)
    nz, ny, nx = solid.shape
    rho = report["case"]["density_kg_m3"]
    h = float(np.float32(report["case"]["cell_size_m"]))
    ids = np.arange(nz * ny).reshape(nz, ny)
    edges = np.vstack(
        (
            np.column_stack((ids[:, :-1].ravel(), ids[:, 1:].ravel())),
            np.column_stack((ids.ravel(), np.roll(ids, -1, axis=0).ravel())),
        )
    )
    profile = report["streamwise_sections"]
    np.testing.assert_array_equal(
        np.asarray(profile["midplane_solid_mask"]).reshape(ny, nx), solid[nz // 2]
    )
    assert len(profile["stations"]) == nx + 1
    max_error = 0.0
    for x, station in enumerate(profile["stations"]):
        assert station["face_x"] == x
        np.testing.assert_allclose(station["x_m"], x * h)
        opened = ~(solid[:, :, max(x - 1, 0)] | solid[:, :, min(x, nx - 1)]).ravel()
        a, b = edges[opened[edges].all(axis=1)].T
        adjacency = coo_matrix((np.ones(len(a)), (a, b)), shape=(ny * nz, ny * nz))
        _, labels = connected_components(adjacency, directed=False)
        # Align independent component IDs by their first physical face.
        components = sorted(
            (np.flatnonzero(opened & (labels == k)) for k in np.unique(labels[opened])),
            key=lambda group: group[0],
        )
        assert len(components) == len(station["openings"])
        expected = np.zeros(ny * nz, dtype=int)
        flux = arrays["u_xface_m_s"][:, :, x].ravel().astype(float) * h * h
        forward = np.maximum(0, flux[opened]).sum()
        for i, (group, actual) in enumerate(zip(components, station["openings"]), 1):
            expected[group] = i
            assert actual["id"] == i and len(group) == actual["face_count"]
            values = flux[group]
            positive = np.maximum(values, 0).sum()
            for key, pred in [
                ("area_m2", len(group) * h * h),
                ("forward_flow_m3_s", positive),
                ("reverse_flow_m3_s", np.maximum(-values, 0).sum()),
                ("net_flow_m3_s", values.sum()),
                ("net_mass_flow_kg_s", rho * values.sum()),
            ]:
                np.testing.assert_allclose(actual[key], pred, rtol=2e-7, atol=1e-16)
            if forward:
                np.testing.assert_allclose(
                    actual["forward_fraction"], positive / forward, rtol=1e-7
                )
            else:
                assert actual["forward_fraction"] is None
            max_error = max(max_error, abs(actual["net_flow_m3_s"] - values.sum()))
        np.testing.assert_array_equal(expected, station["opening_ids"])
        np.testing.assert_allclose(
            station["net_flow_m3_s"], flux[opened].sum(), rtol=2e-7, atol=1e-16
        )
    return {
        "stations": nx + 1,
        "max_openings": max(len(s["openings"]) for s in profile["stations"]),
        "max_abs_opening_flux_error_m3_s": float(max_error),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("field", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            check(json.loads(args.report.read_text()), args.field),
            indent=2,
            allow_nan=False,
        )
    )
