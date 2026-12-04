"""@entry Verify the four-way paired comparison and produce compact, auditable statistics."""
import json
from pathlib import Path
from statistics import mean, median
import sys

out = Path(sys.argv[1])
dest = Path(sys.argv[2])
methods = ["cold", "old", "coarse", "ai"]
labels = json.loads((out / "labels.json").read_text())
manifest = json.loads((out / "manifest.json").read_text())
model = json.loads((out / "model.json").read_text())
heldout = manifest["groups"]["heldout"]
result = {"groups": manifest["groups"], "references": {}, "protocols": {},
          "model": {k:v for k,v in model.items() if k not in ["layers", "train_poses", "validation_poses"]}}
def key(pose):
    return f"y{pose[0]}a{pose[1]}"
for pose in heldout:
    refs = labels[key(pose)]
    assert len(refs) == 2 and all(r["grid"] == [192,80,16] for r in refs)
    result["references"][key(pose)] = [{k:r[k] for k in ("grid","time_s","steps","dp","share","revision")} for r in refs]
result["offlineLabelSeconds"] = sum(labels[key(p)][0]["seconds"] for g in ("training","validation") for p in manifest["groups"][g])
result["referenceSeconds"] = sum(r["seconds"] for p in heldout for r in labels[key(p)])
for protocol in ("ramp","ramp-resident","steady","steady-resident"):
    raw = json.loads((out / f"final-{protocol}.json").read_text())
    assert not raw["adapter"]["isFallbackAdapter"] and not raw["errors"]
    assert raw["steadyInlet"] == protocol.startswith("steady") and raw["resident"] == protocol.endswith("resident")
    rows = [r for r in raw["trials"] if r["r"] > 0]
    rounds = max(r["r"] for r in rows)
    assert rounds==8 and len(rows)==len(heldout)*len(methods)*rounds
    policy = raw["policy"]
    assert policy["streak"]==5 and policy["sampleS"]==.2
    section = dict(cases={}, chrome=raw["chrome"], adapter=raw["adapter"], policy=policy, rounds=rounds,
                   full=raw["full"],half=raw["half"],preloadMs=raw.get("preloadMs"),hashes=raw["hashes"])
    for pose in heldout:
        name = key(pose)
        case = section["cases"][name] = {}
        ref = result["references"][name][-1]
        for m in methods:
            runs = [r for r in rows if r["pose"]==pose and r["method"]==m]
            assert sorted(r["r"] for r in runs)==list(range(1,rounds+1))
            for r in runs:
                h = r["history"][-1]
                assert r["status"]=="passed" and h["streak"]>=policy["streak"] and h["accurate"]
                assert all(h["delta"][k] <= policy[k] for k in ("velocity","pressure","drop","share"))
                assert all(h[k] <= policy[k] for k in ("volumeError","massImbalance"))
                assert r["maxDiv"]<=.0005 and abs(h["dp"]/ref["dp"]-1)<=policy["accuracyDrop"]
                assert abs(h["share"]-ref["share"])<=policy["accuracyShare"]
                assert r["step"]*.2/28>=policy["minS"]
            keys=("totalMs","step","setupMs","rampMs","seedMs","assetMs","inferMs","mapMs","applyMs",
                  "firstStepMs","initialCheckMs","advanceMs","checkMs","coarseMs","preDiv","maxDiv","sweeps")
            data = {k:median(r[k] for r in runs) for k in keys}
            data["totalRangeMs"] = [min(r["totalMs"] for r in runs),max(r["totalMs"] for r in runs)]
            data["dp"]=median(r["result"]["dp"] for r in runs)
            data["share"]=median(r["result"]["share"] for r in runs)
            data["initialDp"]=runs[0]["before"]["dp"]
            data["initialShare"]=runs[0]["before"]["share"]
            data["dropErrorPercent"]=(data["dp"]/ref["dp"]-1)*100
            data["shareErrorPP"]=(data["share"]-ref["share"])*100
            data["postProjectionMaxDiv"]=max(r["maxDiv"] for r in runs)
            if m=="coarse":
                data["coarseSteps"]=median(r["coarse"]["step"] for r in runs)
            case[m]=data
        order=[tuple(r["method"] for r in rows if r["pose"]==pose and r["r"]==i) for i in range(1,rounds+1)]
        assert len(set(order))==4, order
        for m in methods[:-1]:
            case[m]["overAi"]=case[m]["totalMs"]/case["ai"]["totalMs"]
    section["meanCaseMs"]={m:mean(c[m]["totalMs"] for c in section["cases"].values()) for m in methods}
    section["overAi"]={m:t/section["meanCaseMs"]["ai"] for m,t in section["meanCaseMs"].items()}
    result["protocols"][protocol]=section

result["blindFieldErrors"] = json.loads((out / "quality.json").read_text())
dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
for prot, s in result["protocols"].items():
    print(prot, "mean",s["meanCaseMs"],"baseline / AI",s["overAi"])
    for name,c in s["cases"].items():
        print(name, [round(c[m]["totalMs"]) for m in methods], "[steps]", [c[m]["step"] for m in methods],
              "accuracy", round(c["ai"]["dropErrorPercent"],3),round(c["ai"]["shareErrorPP"],3))
