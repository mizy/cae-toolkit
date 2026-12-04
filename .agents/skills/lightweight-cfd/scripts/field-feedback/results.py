"""@entry Verify model, geometry and terminal gates and summarize end-to-end timings."""

import json
import sys
from pathlib import Path
from statistics import median

out = Path(sys.argv[1])
dest = Path(sys.argv[2])


def read(name):
    return json.loads((out / name).read_text())


refs = read("fine.json")
groups = read("cases.json")
audit = read("final-audit.json")
parity = read("parity.json")
collect = read("collect.json")
assert len(collect["trials"]) == 19 and all(
    v["status"] == "passed" and not v["fallback"] for v in collect["trials"]
)
assert not audit["errors"] and not collect["errors"]
result = {
    "groups": groups,
    "field_audit": audit["trials"],
    "native_onnx_parity": parity,
    "feedback_count": len(collect["trials"]),
    "validation_loss": read("trained.history.json"),
    "protocols": {},
}
for protocol in ("direct", "ramp"):
    raw = read("final-" + protocol + ".json")
    assert not raw["errors"]
    assert raw["ramp"] == (protocol == "ramp")
    heldout = {c["name"] for c in groups if c["split"] == "test"}
    rows = [r for r in raw["trials"] if r["round"] > 0]
    assert len(rows) == len(heldout) * 3 * 5
    tab = {
        "cases": {},
        "startup": raw["startup"],
        "solver": raw["solver"],
        "chrome": raw["chrome"],
        "adapter": raw["adapter"],
    }
    for name in sorted(heldout):
        ref = refs[name][-1]
        assert (
            abs(refs[name][-2]["dp"] / ref["dp"] - 1) <= 0.001
            and abs(refs[name][-2]["share"] - ref["share"]) <= 0.0001
        )
        case = tab["cases"][name] = {
            "reference": {"dp": ref["dp"], "share": ref["share"]}
        }
        for method in ("cold", "parent", "trained"):
            runs = [r for r in rows if (r["name"], r["method"]) == (name, method)]
            assert sorted(r["round"] for r in runs) == list(range(1, 6))
            for r in runs:
                h = r["history"][-1]
                policy = raw["solver"]["policy"]
                assert (
                    r["status"] == "passed"
                    and h["accurate"]
                    and h["streak"] >= policy["streak"]
                )
                assert all(
                    h["delta"][k] <= policy[k]
                    for k in ("pressure", "velocity", "drop", "share")
                )
                assert all(h[k] <= policy[k] for k in ("volumeError", "massImbalance"))
                assert (
                    r["maxDiv"] <= 0.0005
                    and abs(r["result"]["dp"] / ref["dp"] - 1) <= policy["accuracyDrop"]
                )
                assert (
                    abs(r["result"]["share"] - ref["share"]) <= policy["accuracyShare"]
                )
            case[method] = {
                k: median(t[k] for t in runs)
                for k in (
                    "totalMs",
                    "step",
                    "inferMs",
                    "setupMs",
                    "advanceMs",
                    "checkMs",
                    "firstStepMs",
                    "maxDiv",
                )
            }
            case[method].update(
                milliseconds=[t["totalMs"] for t in runs],
                fallback_count=sum(t.get("fallback", False) for t in runs),
                dp=runs[0]["result"]["dp"],
                share=runs[0]["result"]["share"],
            )
        print(
            protocol,
            name,
            [
                (
                    m,
                    round(case[m]["totalMs"]),
                    round(case[m]["inferMs"]),
                    case[m]["step"],
                )
                for m in ("cold", "parent", "trained")
            ],
        )
    result["protocols"][protocol] = tab
for stem in ("native-plate", "native-check"):
    if (out / (stem + ".json")).exists():
        check = read(stem + ".json")
        result[stem] = {
            k: check.get(k)
            for k in (
                "status",
                "steps",
                "fallback",
                "rejected_reason",
                "checkpoint_sha256",
                "solver_revision",
            )
        }
if (out / "next-solve.json").exists():
    nxt = read("next-solve.json")
    result["next_generation_smoke"] = {
        "checkpoint": nxt["startup"]["trained"]["source_sha256"],
        "status": nxt["trials"][-1]["status"],
        "step": nxt["trials"][-1]["step"],
        "fallback": nxt["trials"][-1]["fallback"],
    }
dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
