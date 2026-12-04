"""@entry Register accepted feedback in a local training corpus, preserving geometry-group splits."""

import fcntl
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .steady import read_sample


def register(args):
    sample = args.sample.resolve()
    audit = json.loads((sample / "sample.json").read_text())
    if audit["split"] not in ("unassigned", args.split):
        raise ValueError("A declared geometry partition cannot be reassigned")
    record = {
        "name": audit["name"],
        "maskHash": audit["maskHash"],
        "family": audit["family"],
        "split": audit["split"],
    }
    read_sample(sample.parent, record, audit["side"], source=sample)
    root = args.data.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for key in ("caseSha256", "acceptedFieldSha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", audit[key]):
            raise ValueError("Invalid feedback digest")
    identity = audit["caseSha256"] + "-" + audit["acceptedFieldSha256"]
    new = {
        "name": identity,
        "maskHash": record["maskHash"],
        "family": record["family"],
        "split": args.split,
    }
    with (root / ".feedback.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = root / "cases.json"
        rows = json.loads(index.read_text()) if index.exists() else []
        for row in rows:
            if row["maskHash"] == new["maskHash"] and row["split"] != args.split:
                raise ValueError("This geometry already belongs to another partition")
            if row["name"] == identity:
                print(identity)
                return
        target = root / identity
        # Publish the immutable sample before exposing it in the atomic index.
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / identity
                shutil.copytree(sample, stage)
                read_sample(root, new, audit["side"], source=stage)
                stage.rename(target)
        read_sample(root, new, audit["side"])
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            json.dump(rows + [new], f, indent=2)
            name = f.name
        try:
            os.replace(name, index)
        finally:
            Path(name).unlink(missing_ok=True)
        print(identity)
