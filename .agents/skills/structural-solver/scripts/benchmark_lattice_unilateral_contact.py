#!/usr/bin/env python3
"""Solve compression-only BCC bending contact on the saved T10 decks."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from assembly import assemble, elasticity_D
from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, TRAVEL_M, pad_nodes
from benchmark_lattice_cross_mode_shear import FINE_BCC_DECK
from benchmark_lattice_layer_shear import material_for_ratio
from benchmark_pla_lattice_transfer import DATASET, FORCE_BALANCE_LIMIT, loading_slope
from benchmark_print import measure_native
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import NATIVE_BIN, assemble_native_csr


# Converts gaps to force units for the active-set update. The elastic solves use hard constraints.
CONTACT_STIFFNESS_N_PER_M = 1e6
GROUPS = ("head", "left", "right")
GAP_TOLERANCE_M = 1e-10
FORCE_TOLERANCE_N = 1e-7


def contact_state(u, reactions, dofs, signs, limits):
    """Return positive separation and positive compressive force for either contact side."""
    reaction_by_dof = dict(reactions)
    forces = -signs * np.array([reaction_by_dof.get(int(dof), 0.) for dof in dofs])
    return signs * (limits - u[dofs]), forces


def next_contact_set(score, active, on_head, head_entry_limit):
    proposed = score > FORCE_TOLERANCE_N
    if head_entry_limit is not None:
        entering = np.flatnonzero(proposed & ~active & on_head)
        if len(entering) > head_entry_limit:
            omitted = np.argsort(score[entering], kind="stable")[:-head_entry_limit]
            proposed[entering[omitted]] = False
    return proposed


def solve_step(label, conditions, mesh, target, *, reuse, condensed=None, projection_limit=None, projected_state=None):
    prefix = target / f"{label}-result"
    summary = prefix.with_suffix(".summary.json")
    if reuse and summary.exists():
        if json.loads((target / f"{label}-conditions.json").read_text()) != {**conditions, "backend": "cpu"}:
            raise ValueError(f"saved contact conditions differ at {label}")
        stats = json.loads(summary.read_text())
        u = np.fromfile(prefix.with_suffix(".u.bin"), dtype="<f8")
        seconds = stats["time_total_s"]
    elif (condensed is not None and condensed.accepts(conditions["nodal"]["fixed_dofs"])
          and (projection_limit is None or condensed.uncached_columns(conditions["nodal"]["fixed_dofs"]) <= projection_limit)):
        if projected_state is None:
            stats, u = condensed.solve(conditions["nodal"])
        else:
            stats, u = condensed.recover_projected(projected_state)
        seconds = stats["time_total_s"]
        (target / f"{label}-conditions.json").write_text(json.dumps({**conditions, "backend": "cpu"}))
        u.astype("<f8", copy=False).tofile(prefix.with_suffix(".u.bin"))
        summary.write_text(json.dumps(stats, allow_nan=False))
    else:
        stats, u = measure_native(label, NATIVE_BIN, "cpu", mesh, target, conditions, 1, timeout=450.)
        if u is None:
            raise RuntimeError(f"contact linear solve failed at {label}: {stats['error']}")
        seconds = stats["seconds"]["native"]
    if (u.shape != (len(conditions["nodal"]["load_vector"]),) or stats["reaction_balance"] > FORCE_BALANCE_LIMIT
            or not 0. <= stats["relative_free_residual"] <= 1e-8):
        raise RuntimeError(f"contact solution failed the equilibrium check at {label}")
    return stats, u, seconds


def solve_contact(case, mesh, target, nodes, groups, material, *, initial=None, travel_m=TRAVEL_M,
                  initial_gap_m=None, reuse=False, max_iterations=30, condensed=None, projection_limit=None,
                  boundary_trials=False, head_entry_limit=None, support_tangential_motion=None,
                  support_stick_mask=None):
    """Update the active normal constraints and verify the unilateral contact conditions."""
    target.mkdir(parents=True, exist_ok=True)
    contact_nodes = np.concatenate([groups[name] for name in GROUPS])
    dofs = 3 * contact_nodes + 2
    on_head = np.arange(len(dofs)) < len(groups["head"])
    signs = np.where(on_head, 1., -1.)
    limits = np.where(on_head, -travel_m, 0.)
    if initial_gap_m is not None:
        gap = np.asarray(initial_gap_m)
        if gap.shape != limits.shape or not np.isfinite(gap).all() or np.any(gap < 0.):
            raise ValueError("the fixture gaps must be finite and nonnegative at every contact node")
        limits += signs * gap
    if not np.isfinite(travel_m) or travel_m <= 0.:
        raise ValueError("the head travel must be positive and finite")
    lateral = [i for i in case["nodal"]["fixed_dofs"] if i % 3 != 2]
    if support_tangential_motion is not None:
        support_tangential_motion = np.asarray(support_tangential_motion)
        if support_tangential_motion.shape != (len(contact_nodes), 2) or not np.isfinite(support_tangential_motion).all():
            raise ValueError("the support displacement reference must have two components per contact candidate")
    sticking_upon_entry = None
    if support_stick_mask is not None:
        if support_tangential_motion is None or np.shape(support_stick_mask) != dofs.shape:
            raise ValueError("a retained stick mask must match the support motion reference")
        sticking_upon_entry = np.asarray(support_stick_mask, dtype=bool) & ~on_head
        requested_sticking = int(sticking_upon_entry.sum())
    active = np.ones(len(dofs), dtype=bool) if initial is None else initial.copy()
    zero_load = [0.] * (3 * len(nodes))
    history = []
    seen = set()
    previous_active = None
    start = perf_counter()
    for iteration in range(max_iterations):
        key = active.tobytes() if sticking_upon_entry is None else active.tobytes() + sticking_upon_entry.tobytes()
        if key in seen:
            raise RuntimeError(f"unilateral contact repeated an active set at iteration {iteration + 1}")
        seen.add(key)
        contact_xy = nodes[contact_nodes[active], :2]
        # Both the head and support constraints restrain the normal rigid modes.
        if (not np.any(active & on_head) or not np.any(active & ~on_head) or len(contact_xy) < 3
                or np.linalg.matrix_rank(contact_xy - contact_xy[0]) != 2):
            raise RuntimeError("the current contact set cannot restrain the specimen")
        driven = active & on_head
        moving = active & (on_head | (limits != 0.))
        prescribed = [[int(dof), float(value)] for dof, value in zip(dofs[moving], limits[moving], strict=True)]
        fixed_dofs = [*lateral, *dofs[active].tolist()]
        tangential = []
        if support_tangential_motion is not None:
            sticking = active & ~on_head
            if sticking_upon_entry is not None:
                sticking &= sticking_upon_entry
            ids = (3 * contact_nodes[sticking, None] + np.arange(2)).ravel()
            values = support_tangential_motion[sticking].ravel()
            entries = [(int(i), float(value)) for i, value in zip(ids, values, strict=True) if i not in lateral]
            fixed_dofs.extend(i for i, _ in entries)
            tangential = [[i, value] for i, value in entries if value != 0.]
            prescribed.extend(tangential)
        conditions = {"material": material, "nodal": {
            "fixed_dofs": fixed_dofs, "load_nodes": contact_nodes[driven].tolist(),
            "load_vector": zero_load, "prescribed_displacements_m": prescribed,
        }}
        label = f"contact-{iteration + 1:02d}"
        limit = projection_limit
        if (limit is not None and previous_active is not None
                and np.count_nonzero(active ^ previous_active) <= max(4, .2 * active.sum())):
            # A nearly unchanged set is more likely to repay the cached projections.
            limit *= 4
        existing = target / f"{label}-result.summary.json"
        preview_seconds = 0.
        projected_state = None
        if (boundary_trials and condensed is not None and not (reuse and existing.exists())
                and condensed.accepts(conditions["nodal"]["fixed_dofs"])
                and (limit is None or condensed.uncached_columns(conditions["nodal"]["fixed_dofs"]) <= limit)):
            if hasattr(condensed, "projected_state"):
                projected_state = condensed.projected_state(conditions["nodal"]["fixed_dofs"], prescribed, dofs)
                trial_u, reactions, preview_seconds = projected_state.displacement, projected_state.reactions, projected_state.seconds
            else:
                trial_u, reactions, preview_seconds = condensed.preview(conditions["nodal"]["fixed_dofs"], prescribed, dofs)
            trial_gap = signs * (limits - trial_u)
            trial_force = -signs * np.array([reactions.get(int(dof), 0.) for dof in dofs])
            if trial_gap.min() < -GAP_TOLERANCE_M or trial_force.min() < -FORCE_TOLERANCE_N:
                history.append({"iteration": iteration + 1, "active_nodes": int(active.sum()),
                                "head_force_n": float(trial_force[on_head].sum()), "minimum_gap_m": float(trial_gap.min()),
                                "minimum_compression_n": float(trial_force.min()), "native_seconds": preview_seconds,
                                "algorithm": "projected contact trial"})
                previous_active = active
                active = next_contact_set(trial_force - CONTACT_STIFFNESS_N_PER_M * trial_gap, active, on_head, head_entry_limit)
                if sticking_upon_entry is not None:
                    sticking_upon_entry &= active
                continue
        stats, u, seconds = solve_step(label, conditions, mesh, target, reuse=reuse, condensed=condensed,
                                       projection_limit=limit, projected_state=projected_state)
        gap, force = contact_state(u, stats["prescribed_reactions_n"], dofs, signs, limits)
        head_force = float(force[on_head].sum())
        work = float((-signs * limits) @ force)
        if tangential:
            reactions = dict(stats["prescribed_reactions_n"])
            work += sum(reactions[i] * value for i, value in tangential)
        if (not np.isfinite(gap).all() or not np.isfinite(force).all() or work <= 0.
                or not np.isclose(2. * stats["strain_energy_j"], work, rtol=1e-6, atol=0.)):
            raise RuntimeError(f"contact linear solution failed the work check at {label}")
        row = {"iteration": iteration + 1, "active_nodes": int(active.sum()), "head_force_n": head_force,
               "minimum_gap_m": float(gap.min()), "minimum_compression_n": float(force.min()),
               "maximum_complementarity_j": float(np.max(np.abs(gap * force))),
               "reaction_balance": stats["reaction_balance"], "relative_free_residual": stats["relative_free_residual"],
               "relative_load_work_error": abs(2. * stats["strain_energy_j"] / work - 1.),
               "native_seconds": seconds + preview_seconds, "algorithm": stats["algorithm"]}
        if preview_seconds:
            row["accepted_preview_seconds"] = preview_seconds
        if stats.get("recovered_from_projected_state"):
            row["recovered_from_projected_state"] = True
        if "cached_contact_columns" in stats:
            row["cached_contact_columns"] = stats["cached_contact_columns"]
            row["cached_release_columns"] = stats.get("cached_release_columns", 0)
            row["projection_seconds"] = stats["time_projection_s"]
        history.append(row)
        print(target.name, row, flush=True)
        if (gap.min() >= -GAP_TOLERANCE_M and force.min() >= -FORCE_TOLERANCE_N
                and np.max(np.abs(gap[active])) <= GAP_TOLERANCE_M):
            group_rows = {}
            offset = 0
            for name in GROUPS:
                section = slice(offset, offset + len(groups[name]))
                reaction = force[section]
                net = float(reaction.sum())
                positions = nodes[groups[name]]
                group_rows[name] = {"candidate_nodes": len(groups[name]), "active_nodes": int(active[section].sum()),
                                    "compressive_force_n": net,
                                    "force_weighted_x_mm": float(1000. * reaction @ positions[:, 0] / net) if net > 0. else None,
                                    "force_weighted_y_mm": float(1000. * reaction @ positions[:, 1] / net) if net > 0. else None,
                                    "loaded_width_mm": float(1000. * np.ptp(positions[reaction > FORCE_TOLERANCE_N, 1]))
                                    if np.any(reaction > FORCE_TOLERANCE_N) else 0.}
                offset += len(groups[name])
            support_force = sum(group_rows[name]["compressive_force_n"] for name in ("left", "right"))
            if (head_force <= 0. or not np.isclose(support_force, head_force, rtol=1e-7, atol=0.)
                    or any(group_rows[name]["compressive_force_n"] <= 0. for name in ("left", "right"))):
                raise RuntimeError("the head load must balance the two compressive support reactions")
            state = {"raw_stiffness_n_per_mm": head_force / (1000. * travel_m), "contact_groups": group_rows,
                    "head_force_n": head_force, "head_travel_mm": 1000. * travel_m,
                    "effective_support_span_mm": group_rows["right"]["force_weighted_x_mm"] - group_rows["left"]["force_weighted_x_mm"],
                    "linear_solves": history, "total_native_seconds": sum(row["native_seconds"] for row in history),
                    "driver_wall_seconds": perf_counter() - start, "maximum_allowed_penetration_m": GAP_TOLERANCE_M,
                    "maximum_allowed_tension_n": FORCE_TOLERANCE_N,
                    "converged_displacement": str(target / f"{label}-result.u.bin"),
                    "converged_conditions": str(target / f"{label}-conditions.json")}
            if sticking_upon_entry is not None:
                state["retained_stick_nodes"] = int(sticking_upon_entry.sum())
                state["released_stick_nodes"] = requested_sticking - state["retained_stick_nodes"]
            return state
        previous_active = active
        active = next_contact_set(force - CONTACT_STIFFNESS_N_PER_M * gap, active, on_head, head_entry_limit)
        if sticking_upon_entry is not None:
            sticking_upon_entry &= active
    raise RuntimeError(f"unilateral contact did not converge within {max_iterations} linear solves")


def source_deck(root, grid):
    relative = FINE_BCC_DECK if grid == 6 else f"structural-pla-lattice-convergence/nested-six/BCC/round-{grid}"
    return root / relative


def seed_mesh(root, report):
    deck = source_deck(root, report["grid"])
    mesh = deck / "lattice-t10.msh"
    if sha256(mesh.read_bytes()).hexdigest() != report["mesh_sha256"]:
        raise ValueError("the warm-start mesh changed")
    coarse, _, _ = read_msh22(mesh)
    owner = json.loads((deck / "t10-conditions.json").read_text())
    original, _ = pad_nodes(coarse, owner, PAD_HALF_WIDTH_MM)
    return coarse, original


def seed_contact(root, report, nodes, groups):
    """Map the previous grid's near-contact nodes to the same pad on the finer grid."""
    coarse, original = seed_mesh(root, report)
    displacement = np.fromfile(report["converged_displacement"], dtype="<f8")
    if displacement.shape != (3 * len(coarse),) or not np.isfinite(displacement).all():
        raise ValueError("the warm-start field must belong to the previous grid")
    vertical = displacement[2::3]
    active = []
    for name in GROUPS:
        candidates = original[name]
        nearest = cKDTree(coarse[candidates, :2]).query(nodes[groups[name], :2])[1]
        gap = -TRAVEL_M - vertical[candidates] if name == "head" else vertical[candidates]
        # Keep a small buffer around the closed region to account for the grid change.
        active.append(gap[nearest] <= .15e-6)
    return np.concatenate(active)


def seed_roller_stages(root, report, nodes, groups):
    """Map each converged coarse roller stage to its corresponding fine stage."""
    coarse, original = seed_mesh(root, report)
    mapped = []
    for name in GROUPS:
        candidates = np.asarray(original[name])
        distance, nearest = cKDTree(coarse[candidates, :2]).query(nodes[groups[name], :2])
        # Nested meshes retain the coarse contact points. Exact injection avoids
        # tying every new fine node in the neighborhood of a coarse point.
        mapped.append(np.where(distance <= 1e-9, 3 * candidates[nearest] + 2, -1))
    dofs = np.concatenate(mapped)
    stages = []
    for stage in report["stages"]:
        fixed = json.loads(Path(stage["converged_conditions"]).read_text())["nodal"]["fixed_dofs"]
        stages.append((stage["head_travel_mm"], np.isin(dofs, fixed)))
    return stages


def check_force_sample(result, mesh, target, groups, force_n, *, reuse):
    """Check that an independently solved zero-gap load has the same scaled field and signs."""
    conditions = json.loads(Path(result["converged_conditions"]).read_text())
    multiplier = force_n / (result["raw_stiffness_n_per_mm"] * TRAVEL_M * 1000.)
    travel = TRAVEL_M * multiplier
    conditions["nodal"]["prescribed_displacements_m"] = [
        [dof, -travel] for dof, _ in conditions["nodal"]["prescribed_displacements_m"]
    ]
    stats, u, seconds = solve_step("check-high-force", conditions, mesh, target, reuse=reuse)
    baseline = np.fromfile(result["converged_displacement"], dtype="<f8")
    field_error = float(np.linalg.norm(u / multiplier - baseline) / np.linalg.norm(baseline))
    dofs = 3 * np.concatenate([groups[name] for name in GROUPS]) + 2
    on_head = np.arange(len(dofs)) < len(groups["head"])
    gap, force = contact_state(u, stats["prescribed_reactions_n"], dofs,
                               np.where(on_head, 1., -1.), np.where(on_head, -travel, 0.))
    balance = float(force[on_head].sum())
    if (field_error > 1e-6 or gap.min() < -GAP_TOLERANCE_M or force.min() < -FORCE_TOLERANCE_N
            or not np.isclose(balance, force_n, rtol=1e-6, atol=0.)
            or not np.isclose(2. * stats["strain_energy_j"], balance * travel, rtol=1e-6, atol=0.)):
        raise RuntimeError("the independent load check failed field, contact, or work agreement")
    return {"requested_force_n": force_n, "native_force_n": balance, "relative_displacement_error": field_error,
            "native_seconds": seconds, "minimum_gap_m": float(gap.min()), "minimum_compression_n": float(force.min())}


def roller_gap(offset_m, radius_m):
    """Vertical clearance from a cylinder's tangent plane, with its axis along y."""
    offset = np.asarray(offset_m, dtype=float)
    if not np.isfinite(radius_m) or radius_m <= 0. or not np.isfinite(offset).all() or np.any(np.abs(offset) >= radius_m):
        raise ValueError("roller radius must exceed the lateral extent of the candidate band")
    return offset**2 / (radius_m + np.sqrt((radius_m - offset) * (radius_m + offset)))


def head_tilt_gap(y_m, tilt_deg, width_bounds_m):
    """Vertical relief along a tilted head from the end that first touches."""
    if not np.isfinite(tilt_deg) or abs(tilt_deg) >= 90.:
        raise ValueError("head tilt must be finite and between -90 and 90 degrees")
    slope = np.tan(np.deg2rad(tilt_deg))
    reference = width_bounds_m[0] if slope >= 0. else width_bounds_m[1]
    return slope * (np.asarray(y_m) - reference)


def force_interpolation_terms(states, tied_stiffness_n_per_m, material_scale):
    """Return the constant and t*(1-t) terms of the squared head-force error bound."""
    result = []
    scale = 2. * tied_stiffness_n_per_m / material_scale**2
    for (gap_left, force_left), (gap_right, force_right) in zip(states[:-1], states[1:], strict=True):
        # Interpolation preserves feasibility and elastic equilibrium. The cross
        # terms in its energy gap have coefficient t*(1-t) <= 1/4.
        gap_left, gap_right = np.maximum(gap_left, 0.), np.maximum(gap_right, 0.)
        force_left, force_right = np.maximum(force_left, 0.), np.maximum(force_right, 0.)
        end_gap = max(float(gap_left @ force_left), float(gap_right @ force_right))
        cross_gap = float(gap_left @ force_right + gap_right @ force_left)
        # The fully constrained unit-head displacement maps elastic energy norm
        # error to net head force by Cauchy-Schwarz.
        result.append((scale * end_gap, scale * cross_gap))
    return result


def force_interpolation_bounds(states, tied_stiffness_n_per_m, material_scale):
    """Bound head-force interpolation error across each complete segment."""
    return [float(np.sqrt(floor + .25 * cross)) for floor, cross in
            force_interpolation_terms(states, tied_stiffness_n_per_m, material_scale)]


def window_stiffness_bounds(force, head_travel, margins, windows, series, *, local_terms=None):
    """Propagate interval force bounds through the same compliance regression as the experiments."""
    bounds = []
    for low, high in windows:
        samples = np.linspace(low, high, 31)
        indices = np.minimum(np.searchsorted(force, samples, side="right") - 1, len(force) - 2)
        # Force is monotone because it is the travel derivative of the convex contact energy.
        if local_terms is None:
            margin = margins[indices]
            low_force = np.maximum(samples - margin, force[indices])
            high_force = np.minimum(samples + margin, force[indices + 1])
            lower = np.interp(low_force, force, head_travel)
            upper = np.interp(high_force, force, head_travel)
        else:
            floor, cross = np.asarray(local_terms)[indices].T
            interval = force[indices + 1] - force[indices]
            measured = samples - force[indices]
            # Invert (measured - interval*t)^2 <= floor + cross*t*(1-t).
            quadratic = interval**2 + cross
            linear = measured * interval + .5 * cross
            spread = np.sqrt(cross * measured * (interval - measured) + .25 * cross**2 + quadratic * floor)
            start = head_travel[indices]
            span = head_travel[indices + 1] - start
            lower = start + span * np.clip((linear - spread) / quadratic, 0., 1.)
            upper = start + span * np.clip((linear + spread) / quadratic, 0., 1.)
        lower += series * samples
        upper += series * samples
        weights = samples - samples.mean()
        weights /= weights @ weights
        low_compliance = float(weights @ np.where(weights > 0., lower, upper))
        high_compliance = float(weights @ np.where(weights > 0., upper, lower))
        bounds.append([1. / high_compliance, 1. / low_compliance if low_compliance > 0. else None])
    return bounds


def roller_layout(case, nodes, groups, radius_mm, head_tilt_deg):
    """Return the shared candidate relief, tangent lines, and exterior clearance nodes."""
    contact_nodes = np.concatenate([groups[name] for name in GROUPS])
    on_head = np.arange(len(contact_nodes)) < len(groups["head"])
    existing = case["nodal"]
    load = np.asarray(existing["load_nodes"])
    bottom = np.asarray([dof // 3 for dof in existing["fixed_dofs"] if dof % 3 == 2])
    lines = (load, bottom[nodes[bottom, 0] < 0.], bottom[nodes[bottom, 0] > 0.])
    centers = np.array([nodes[line, 0].mean() for line in lines])
    if not np.allclose(centers, [0., -.032, .032], atol=1e-8, rtol=0.):
        raise ValueError("cylinder axes must match the original 64 mm bending fixture")
    offsets = nodes[contact_nodes, 0] - np.repeat(centers, [len(groups[name]) for name in GROUPS])
    radius_m = radius_mm / 1000.
    gaps = roller_gap(offsets, radius_m)
    top_plane = nodes[:, 2].max()
    top_y = nodes[np.abs(nodes[:, 2] - top_plane) <= 1e-9, 1]
    width_bounds = (top_y.min(), top_y.max())
    gaps[on_head] += head_tilt_gap(nodes[contact_nodes[on_head], 1], head_tilt_deg, width_bounds)
    edge_gap_mm = float(1000. * np.ptp(head_tilt_gap(width_bounds, head_tilt_deg, width_bounds)))
    outside = {}
    for name, center in zip(GROUPS, centers, strict=True):
        plane = nodes[:, 2].max() if name == "head" else nodes[:, 2].min()
        offset = nodes[:, 0] - center
        selection = (np.abs(nodes[:, 2] - plane) <= 1e-9) & (np.abs(offset) > PAD_HALF_WIDTH_MM / 1000.)
        selection &= np.abs(offset) < radius_m
        relief = roller_gap(offset[selection], radius_m)
        if name == "head":
            relief += head_tilt_gap(nodes[selection, 1], head_tilt_deg, width_bounds)
        outside[name] = (3 * np.flatnonzero(selection) + 2, relief)
    active = np.isin(contact_nodes, np.concatenate(lines))
    return 3 * contact_nodes + 2, on_head, gaps, active, centers, edge_gap_mm, outside


def check_roller_exterior(step, outside):
    movement = np.memmap(step["converged_displacement"], dtype="<f8", mode="r")
    clearance = {}
    for name, (vertical_dofs, relief) in outside.items():
        if len(vertical_dofs):
            approach = (step["head_travel_mm"] / 1000. + movement[vertical_dofs]) if name == "head" else -movement[vertical_dofs]
            clearance[name] = float(np.min(relief - approach))
    if min(clearance.values(), default=0.) < -GAP_TOLERANCE_M:
        raise RuntimeError("an exterior node beyond the cylinder candidate bands penetrated the fixture")
    return clearance


def solve_roller_path(case, mesh, output, nodes, groups, material, calibration, radius_mm, windows, *,
                      reuse, verify, tied_stiffness=None, condensed=None, head_tilt_deg=0., seed_stages=None):
    dofs, on_head, gaps, active, centers, edge_gap_mm, outside = roller_layout(case, nodes, groups, radius_mm, head_tilt_deg)
    normal = np.where(on_head, 1., -1.)
    travel_stations = np.array([.03, .085, .145, .225]) + edge_gap_mm * np.array([.15, .5, .5, .6])
    active &= ~on_head | (gaps < travel_stations[0] / 1000.)
    stages = []
    # Screen very large provisional sets before paying to cache their columns.
    projection_limit = 96 if head_tilt_deg else None
    for index, travel_mm in enumerate(travel_stations, 1):
        if seed_stages is not None:
            source_travel, active = seed_stages[index - 1]
            if not np.isclose(source_travel, travel_mm, atol=1e-8, rtol=0.):
                raise ValueError("coarse and fine roller paths must use the same stations")
            saved = output / f"travel-{index:02d}/contact-01-conditions.json"
            if reuse and saved.is_file():
                active = np.isin(dofs, json.loads(saved.read_text())["nodal"]["fixed_dofs"])
        elif stages:
            prior = stages[-1]
            movement = np.memmap(prior["converged_displacement"], dtype="<f8", mode="r")[dofs]
            guess = movement * (travel_mm / prior["head_travel_mm"])
            limit = normal * gaps - np.where(on_head, travel_mm / 1000., 0.)
            active |= normal * (limit - guess) < -GAP_TOLERANCE_M
        step = solve_contact(case, mesh, output / f"travel-{index:02d}", nodes, groups, material,
                             initial=active, travel_m=travel_mm / 1000., initial_gap_m=gaps, reuse=reuse,
                             condensed=condensed, projection_limit=projection_limit,
                             max_iterations=64 if head_tilt_deg else 30,
                             boundary_trials=condensed is not None and condensed.disk_cache is not None)
        step["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(step, outside)
        force = step["head_force_n"] / calibration["material_compliance_scale"]
        step["calibrated_force_n"] = force
        step["calibrated_travel_mm"] = travel_mm + force * calibration["series_compliance_mm_per_n"]
        stages.append(step)
        solved = json.loads(Path(step["converged_conditions"]).read_text())
        active = np.isin(dofs, solved["nodal"]["fixed_dofs"])
        print(f"Roller travel {travel_mm:g} mm: {force:.4f} N, {len(step['linear_solves'])} solves", flush=True)
    force = np.array([0., *(step["calibrated_force_n"] for step in stages)])
    travel = np.array([0., *(step["calibrated_travel_mm"] for step in stages)])
    if not np.all(np.diff(force) > 0.) or force[-1] < windows[-1][-1]:
        raise ValueError("the roller path must rise through the benchmark load windows")
    slopes = [loading_slope(travel, force, (lo / force[-1], hi / force[-1])) for lo, hi in windows]
    result = {"radius_mm_assumed": radius_mm, "axis_spacing_mm": float(1000. * (centers[2] - centers[1])),
              "head_tilt_deg_assumed": head_tilt_deg, "head_edge_gap_mm": edge_gap_mm,
              "stages": stages, "predicted_window_stiffness_n_per_mm": [s["stiffness"] for s in slopes],
              "combined_native_seconds": sum(s["total_native_seconds"] for s in stages)}
    if tied_stiffness is not None:
        states = [(gaps, np.zeros(len(gaps)))]
        for step in stages:
            u_path = Path(step["converged_displacement"])
            stats = json.loads(u_path.with_name(u_path.name.removesuffix(".u.bin") + ".summary.json").read_text())
            limit = normal * gaps - np.where(on_head, step["head_travel_mm"] / 1000., 0.)
            states.append(contact_state(np.memmap(u_path, dtype="<f8", mode="r"), stats["prescribed_reactions_n"],
                                        dofs, normal, limit))
        margins = force_interpolation_bounds(
            states, 1000. * tied_stiffness, calibration["material_compliance_scale"],
        )
        result["interpolation_force_error_bound_n_by_interval"] = margins
        head_travel = np.array([0., *(step["head_travel_mm"] for step in stages)])
        result["interpolation_stiffness_bounds_n_per_mm_by_window"] = window_stiffness_bounds(
            force, head_travel, np.asarray(margins), windows, calibration["series_compliance_mm_per_n"],
        )
    if verify:
        checks = [("independent_midpoint_check", "interpolation-check", len(stages) - 2)]
        if head_tilt_deg:
            checks.append(("independent_seating_midpoint_check", "seating-interpolation-check", 0))
        samples = list(zip(travel, force, strict=True))
        for field, folder, left_index in checks:
            bracket = stages[left_index:left_index + 2]
            midpoint = float(np.mean([step["head_travel_mm"] for step in bracket]))
            union = np.zeros(len(dofs), dtype=bool)
            for step in bracket:
                solved = json.loads(Path(step["converged_conditions"]).read_text())
                union |= np.isin(dofs, solved["nodal"]["fixed_dofs"])
            check = solve_contact(case, mesh, output / folder, nodes, groups, material,
                                  initial=union, travel_m=midpoint / 1000., initial_gap_m=gaps, reuse=reuse,
                                  condensed=condensed, projection_limit=projection_limit,
                                  max_iterations=64 if head_tilt_deg else 30,
                                  boundary_trials=condensed is not None and condensed.disk_cache is not None)
            actual_force = check["head_force_n"] / calibration["material_compliance_scale"]
            estimate = float(np.mean([step["calibrated_force_n"] for step in bracket]))
            if tied_stiffness is not None and abs(estimate - actual_force) > margins[left_index + 1] + 1e-6:
                raise RuntimeError("the independent midpoint lies outside the interpolation force bound")
            result[field] = {"travel_mm": midpoint, "actual_force_n": actual_force,
                             "interpolated_force_n": estimate, "relative_error": estimate / actual_force - 1.,
                             "linear_solves": check["linear_solves"], "native_seconds": check["total_native_seconds"]}
            samples.append((midpoint + actual_force * calibration["series_compliance_mm_per_n"], actual_force))
        if head_tilt_deg:
            refined_travel, refined_force = np.asarray(sorted(samples)).T
            if np.any(np.diff(refined_force) <= 0.):
                raise ValueError("each independent load must lie within its force interval")
            result["window_stiffness_with_midpoints_n_per_mm"] = [
                loading_slope(refined_travel, refined_force, (lo / force[-1], hi / force[-1]))["stiffness"]
                for lo, hi in windows
            ]
    return result


def main():
    """@entry Check BCC fixture contact against measurements with the existing material fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=int, choices=(3, 4, 5, 6), default=4)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--verify-load", action="store_true")
    parser.add_argument("--seed-from", type=Path, help="converged report from a coarser BCC grid")
    parser.add_argument("--roller-radius-mm", type=float, help="solve the loading path with this assumed cylinder radius")
    parser.add_argument("--head-tilt-deg", type=float, default=0., help="assumed tilt of the cylinder along the specimen width")
    parser.add_argument("--verify-interpolation", action="store_true", help="independently solve the high-travel cylinder midpoint")
    parser.add_argument("--reuse-factor-library", type=Path, help="Accelerate library for exact contact condensation")
    parser.add_argument("--projection-cache", type=Path, help="store and reuse contact responses across runs")
    parser.add_argument("--projection-batch-width", type=int, choices=(8, 16, 32), default=8)
    args = parser.parse_args()
    if args.roller_radius_mm is not None and args.verify_load:
        parser.error("use --verify-interpolation to check a cylinder path load")
    if args.verify_interpolation and args.roller_radius_mm is None:
        parser.error("--verify-interpolation requires --roller-radius-mm")
    if args.reuse_factor_library is not None and args.roller_radius_mm is None:
        parser.error("--reuse-factor-library requires --roller-radius-mm")
    if args.projection_cache is not None and args.reuse_factor_library is None:
        parser.error("--projection-cache requires --reuse-factor-library")
    if args.head_tilt_deg and args.roller_radius_mm is None:
        parser.error("--head-tilt-deg requires --roller-radius-mm")
    root = args.outputs_root
    bounded = root / "structural-lattice-bending-contact/benchmark.json"
    linked = root / "structural-lattice-cross-mode-shear/benchmark.json"
    source = json.loads(bounded.read_text())
    cross = json.loads(linked.read_text())
    if source["dataset"] != DATASET or source["cross_mode_report_sha256"] != sha256(linked.read_bytes()).hexdigest():
        raise ValueError("the fixture and material reports must share the same benchmark")
    deck = source_deck(root, args.grid)
    mesh = deck / "lattice-t10.msh"
    nodes, cells, order = read_msh22(mesh)
    case = json.loads((deck / "t10-conditions.json").read_text())
    if order != 2 or len(case["nodal"]["load_vector"]) != 3 * len(nodes):
        raise ValueError("the contact benchmark requires the original T10 bending deck")
    all_pads, footprints = pad_nodes(nodes, case, PAD_HALF_WIDTH_MM)
    calibration = source["snapshot"]
    material = material_for_ratio(cross["coupon_modulus_mpa"], 2, calibration["shear_ratio"])
    seed = None
    source_digest = sha256(bounded.read_bytes()).hexdigest()
    coarse = None
    if args.seed_from is not None:
        coarse = json.loads(args.seed_from.read_text())
        if coarse["grid"] >= args.grid or coarse["source_report_sha256"] != source_digest:
            raise ValueError("the warm-start report must use the same benchmark on a coarser grid")
    if args.roller_radius_mm is not None:
        windows = source["force_windows_n"]
        mesh_digest = sha256(mesh.read_bytes()).hexdigest()
        tied = None
        pad = source.get("fully_seated_bcc_pads", {}).get("grids", {}).get(str(args.grid))
        flat = root / f"structural-lattice-unilateral-contact/round-{args.grid}/benchmark.json"
        if pad is not None and pad["cases"]["all-pads"]["mesh_sha256"] == mesh_digest:
            tied = pad["cases"]["all-pads"]["stiffness_n_per_mm"]
        elif flat.is_file():
            reference = json.loads(flat.read_text())
            first = reference["linear_solves"][0]
            if (reference["source_report_sha256"] == source_digest and reference["mesh_sha256"] == mesh_digest
                    and first["active_nodes"] == sum(map(len, all_pads.values()))):
                tied = first["head_force_n"] / (1000. * TRAVEL_M)
        seed_stages = None
        if coarse is not None:
            if coarse.get("radius_mm_assumed") != args.roller_radius_mm or coarse.get("head_tilt_deg_assumed", 0.) != args.head_tilt_deg:
                raise ValueError("the warm-start path needs the same cylinder radius and head tilt")
            seed_stages = seed_roller_stages(root, coarse, nodes, all_pads)
        start = perf_counter()
        with ExitStack() as stack:
            condensed = None
            if args.reuse_factor_library is not None:
                if args.projection_cache is not None:
                    stiffness = stack.enter_context(assemble_native_csr(mesh, material))
                else:
                    d = np.asarray(material["stiffness_pa"]) if "stiffness_pa" in material else elasticity_D(material["E"], material["nu"])
                    stiffness, _ = assemble(nodes, cells, d, order)
                contacts = 3 * np.concatenate([all_pads[name] for name in GROUPS]) + 2
                assembled = perf_counter()
                condensed = stack.enter_context(prepare_contact_constraints(
                    stiffness, case["nodal"]["fixed_dofs"], contacts, args.reuse_factor_library,
                    response_batch_width=args.projection_batch_width, projection_cache=args.projection_cache,
                ))
            ready = perf_counter()
            result = solve_roller_path(case, mesh, args.output_dir, nodes, all_pads, material, calibration,
                                       args.roller_radius_mm, windows, reuse=args.reuse, verify=args.verify_interpolation,
                                       tied_stiffness=tied, condensed=condensed, head_tilt_deg=args.head_tilt_deg,
                                       seed_stages=seed_stages)
        if args.seed_from is not None:
            result["initial_contact_from"] = str(args.seed_from)
        if args.reuse_factor_library is not None:
            result["factor_reuse_timing"] = {"assembly_seconds": assembled - start, "factor_seconds": ready - assembled,
                                             "total_wall_seconds": perf_counter() - start,
                                             "cached_contact_columns": len(condensed.projections),
                                             "cached_release_columns": len(condensed.releases), "archive_reuse": args.reuse,
                                             "computed_columns": condensed.computed_columns, "loaded_columns": condensed.loaded_columns}
        medians = np.median(source["measurements"]["BCC"]["stiffness_n_per_mm"], axis=0)
        predicted = np.asarray(result["predicted_window_stiffness_n_per_mm"])
        report = {"dataset": DATASET, "grid": args.grid, "nodes": len(nodes), "elements": len(cells),
                  "mesh_sha256": mesh_digest, "source_report_sha256": source_digest,
                  "fixture": "cylindrical initial clearances with vertical nodal contact", "calibration": calibration,
                  "force_windows_n": windows, "measured_median_n_per_mm": medians.tolist(),
                  "relative_error_to_medians": (predicted / medians - 1.).tolist(),
                  "extra_series_compliance_to_match_medians_um_per_n": (1000. * (1. / medians - 1. / predicted)).tolist(),
                  **result}
        path = args.output_dir / "benchmark.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(path)
        return
    if coarse is not None:
        if "radius_mm_assumed" in coarse:
            raise ValueError("the flat contact path needs a flat warm-start report")
        seed = seed_contact(root, coarse, nodes, all_pads)
    result = solve_contact(case, mesh, args.output_dir, nodes, all_pads, material, initial=seed, reuse=args.reuse)
    previous = source.get("fully_seated_bcc_pads", {}).get("grids", {}).get(str(args.grid))
    mesh_digest = sha256(mesh.read_bytes()).hexdigest()
    if previous is not None:
        pad = previous["cases"]["all-pads"]
        if mesh_digest != pad["mesh_sha256"] or result["raw_stiffness_n_per_mm"] > pad["zero_gap_compression_only_upper_n_per_mm"] * (1. + 1e-6):
            raise ValueError("the unilateral result must satisfy the same-grid energy bound")
    stiffness = 1. / (calibration["material_compliance_scale"] / result["raw_stiffness_n_per_mm"]
                     + calibration["series_compliance_mm_per_n"])
    measured = np.asarray(source["measurements"]["BCC"]["stiffness_n_per_mm"])
    medians = np.median(measured, axis=0)
    report = {"dataset": DATASET, "grid": args.grid, "elements": len(cells), "nodes": len(nodes),
              "mesh_sha256": mesh_digest, "source_report_sha256": source_digest,
              "fixture": "frictionless flat zero-gap nodal pads", "pad_footprints": footprints,
              "calibration": calibration, "force_windows_n": source["force_windows_n"],
              "predicted_stiffness_n_per_mm": stiffness, "measured_median_n_per_mm": medians.tolist(),
              "relative_error_to_medians": (stiffness / medians - 1.).tolist(), **result}
    if args.seed_from is not None:
        report["initial_contact_from"] = str(args.seed_from)
    if args.verify_load:
        report["independent_load_check"] = check_force_sample(
            result, mesh, args.output_dir, all_pads, source["force_windows_n"][-1][-1], reuse=args.reuse,
        )
    (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output_dir / "benchmark.json")


if __name__ == "__main__":
    main()
