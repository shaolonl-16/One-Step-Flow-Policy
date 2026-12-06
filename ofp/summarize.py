"""Summarize available runs, including partial evaluations and mixed protocols."""

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def protocol_signature(summary):
    """Compare method/data settings while ignoring run locations and runtime controls."""
    config = copy.deepcopy(summary.get("config", {}))
    for key in ("seed", "run_dir", "resume"):
        config.pop(key, None)
    for key in ("device", "num_workers", "log_every", "checkpoint_every", "stop_after_epoch"):
        config.get("training", {}).pop(key, None)
    config.get("data", {}).pop("path", None)
    return {"config": config, "dataset_sha256": summary.get("dataset", {}).get("sha256")}


def valid_score(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1


def describe_run(path, summary):
    target = int(summary.get("top_k_target", summary.get("config", {}).get("evaluation", {}).get("top_k", 5)))
    if target < 1:
        raise ValueError(f"Invalid top-k target in {path}: {target}")
    entries = summary.get("top_k", [])
    scores = sorted((item["success_rate"] for item in entries if valid_score(item.get("success_rate"))), reverse=True)[:target]
    notes = []
    if len(scores) != min(target, len(entries)):
        notes.append("Invalid evaluation scores were excluded.")
    # Older summaries withheld top_k_mean until k evaluations; recover it from top_k.
    score = float(np.mean(scores)) if scores else None
    used = len(scores)
    if not entries and valid_score(summary.get("top_k_mean")):
        score = float(summary["top_k_mean"])
        used = summary.get("top_k_used")
        notes.append("Using the saved aggregate; individual evaluation scores are unavailable.")
    complete = used == target if used is not None else bool(summary.get("top_k_complete", False))
    if score is None:
        notes.append("No usable evaluation score yet.")
    elif not complete:
        notes.append(f"Only {used if used is not None else 'an unknown number of'} evaluations contribute to top-{target}.")
    if summary.get("status") != "complete":
        notes.append(f"Training status: {summary.get('status', 'unknown')}.")
    if not summary.get("config") or not summary.get("dataset", {}).get("sha256"):
        notes.append("Protocol or dataset identity is missing; comparability cannot be fully checked.")
    return {"path": str(path), "seed": summary.get("seed"), "status": summary.get("status", "unknown"),
            "epoch": summary.get("epoch"), "num_evaluations": summary.get("num_evaluations", len(entries)),
            "top_k_target": target, "top_k_used": used, "top_k_complete": complete,
            "score": score, "notes": notes}


def statistics(runs):
    scores = [run["score"] for run in runs if run["score"] is not None]
    seeds = sorted({run["seed"] for run in runs if run["seed"] is not None})
    return {"num_runs": len(runs), "num_seeds": len(seeds), "seeds": seeds,
            "num_scored_runs": len(scores), "scores": scores,
            "mean": float(np.mean(scores)) if scores else None,
            "std": float(np.std(scores, ddof=0)) if scores else None}


def aggregate(paths):
    groups = defaultdict(list)
    seen = set()
    for path in paths:
        path = Path(path).expanduser().resolve()
        if path in seen:
            continue
        seen.add(path)
        summary = json.loads(path.read_text())
        groups[(summary["task"], summary["modality"])].append((path, summary))
    output = []
    for (task, modality), summaries in sorted(groups.items()):
        runs, protocols = [], {}
        for path, summary in summaries:
            signature = protocol_signature(summary)
            key = json.dumps(signature, sort_keys=True)
            if key not in protocols:
                protocols[key] = {"id": len(protocols) + 1, "settings": signature, "runs": []}
            protocol = protocols[key]
            run = describe_run(path, summary)
            run["protocol_group"] = protocol["id"]
            protocol["runs"].append(run)
            runs.append(run)
        notes = []
        if len(protocols) > 1:
            notes.append("Overall statistics mix protocols or datasets; compare the protocol_groups for matching settings.")
        duplicates = [seed for seed, count in Counter(run["seed"] for run in runs).items() if seed is not None and count > 1]
        if duplicates:
            notes.append(f"Repeated seeds {sorted(duplicates)}: each distinct run contributes once to the run-level mean.")
        if any(not run["top_k_complete"] for run in runs):
            notes.append("Includes runs with fewer evaluations than the requested top-k.")
        protocol_groups = [{"id": p["id"], "settings": p["settings"], **statistics(p["runs"])} for p in protocols.values()]
        output.append({"task": task, "modality": modality, **statistics(runs),
                       "mixed_protocols": len(protocols) > 1, "notes": notes,
                       "protocol_groups": protocol_groups, "runs": runs})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.summaries), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
