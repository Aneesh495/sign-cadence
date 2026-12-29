"""Check the released isolated-sign evidence. Optional local cache replays all scores."""

from pathlib import Path
import argparse
import numpy as np
from cadence.classifier import load, SEEDS, probabilities, ensemble, CATEGORIES
from cadence.isolated import LABELS
from cadence.io import parse, read, sha, encode
from cadence.errors import require
from .pop_fit import dataset
from .pop_extract import ROOT, UNKNOWN, NEGATIVES

ROOT_DIR = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT_DIR / "research" / "results" / "popsign"


def check_records(records, clips, split, config, negatives=NEGATIVES):
    refs = {row["sha256"]: row for row in clips if row["split"] == split}
    require(len(records) == len(refs), "coverage", "Missing predictions.")
    accepted = correct = correct_accepted = unknown = unknown_accepted = known = 0
    for record in records:
        ref = refs.pop(record["id"])
        target = ref["sign"]
        require(target == record["reference"], "reference", "Label mismatch.")
        known += target in LABELS
        unknown += target in negatives[split]
        scores = record["score"]
        if scores is None:
            require(record["quality"] is not None, "quality", "Unexplained abstention.")
            continue
        require(
            len(scores) == len(CATEGORIES)
            and all(0 <= p <= 1 for p in scores)
            and abs(sum(scores) - 1) < 1e-8,
            "score",
            "Invalid class probabilities.",
        )
        index = max(range(len(scores)), key=scores.__getitem__)
        match = target == CATEGORIES[index]
        correct += match
        other = max(s for i, s in enumerate(scores) if i != index)
        if (
            index >= len(LABELS)
            or record["quality"]
            or scores[index] < config["threshold"]
            or scores[index] - other < config["margin"]
        ):
            continue
        if target in LABELS:
            accepted += 1
            correct_accepted += match
        else:
            unknown_accepted += 1
    return dict(
        known=known,
        correct=correct,
        accepted=accepted,
        correct_accepted=correct_accepted,
        unknown=unknown,
        unknown_accepted=unknown_accepted,
    )


def verify(cache=None):
    model = load()
    config = parse(read(ROOT_DIR / "cadence/weights/isolated.json"))
    manifest = read(EVIDENCE / "manifest.json")
    report = parse(read(EVIDENCE / "report.json"))
    require(
        config == report["config"] and sha(manifest) == config["manifest"],
        "source",
        "Incompatible model.",
    )
    source = parse(manifest)
    require(
        source["license"] == "CC-BY-4.0"
        and source["task"] == "isolated"
        and source["source"] == ROOT
        and source["known"] == list(LABELS)
        and source["unknown"] == list(UNKNOWN)
        and source["negatives"] == parse(encode(NEGATIVES)),
        "rights",
        "Wrong dataset policy.",
    )
    groups = {}
    ids = set()
    for row in source["clips"]:
        require(row["sha256"] not in ids, "leakage", "Duplicate video.")
        ids.add(row["sha256"])
        require(
            groups.setdefault(row["group"], row["split"]) == row["split"],
            "leakage",
            "Shared signer.",
        )
    require(
        source["signers"] == {s: list(groups.values()).count(s) for s in ("train", "val", "test")},
        "split",
        "Signer counts differ.",
    )
    require([t["seed"] for t in report["training"]] == list(SEEDS), "seeds", "Wrong seed set.")
    for trace in report["training"]:
        require(
            trace["steps"] == 110 * ((report["train_samples"] + 23) // 24)
            and len(trace["loss"]) == 110
            and all(v > 0 for v in trace["loss"]),
            "training",
            "Invalid trace.",
        )
    require(
        [r["seed"] for r in report["runs"]] == [*SEEDS, "ensemble", "centroid"],
        "runs",
        "Missing run.",
    )
    for run in report["runs"]:
        counts = check_records(run["rows"], source["clips"], "test", config)
        require(
            all(run["summary"][k] == v for k, v in counts.items()),
            "metrics",
            "Test totals disagree.",
        )
    counts = check_records(report["validation"], source["clips"], "val", config)
    require(
        all(report["validation_summary"][k] == v for k, v in counts.items()),
        "metrics",
        "Validation totals disagree.",
    )
    check_trials(EVIDENCE, source, config, report["runs"][3]["rows"])
    if cache:
        splits, rows, _ = dataset(cache)
        require(encode(rows) == encode(source["clips"]), "inputs", "Cache differs from manifest.")
        for run in report["runs"][:-1]:
            for record, (row, desc) in zip(run["rows"], splits["test"], strict=True):
                require(record["id"] == row["sha256"], "order", "Clip order mismatch.")
                if desc is None:
                    require(record["score"] is None, "replay", "Unexpected prediction.")
                    continue
                if run["seed"] == "ensemble":
                    score = ensemble(desc.features, model.networks)
                    decision = model.predict(desc)
                    if decision.label:
                        require(
                            decision.label == LABELS[int(score.argmax())],
                            "decision",
                            "Wrong label.",
                        )
                else:
                    score = probabilities(desc.features, model.networks[SEEDS.index(run["seed"])])
                require(
                    np.allclose(record["score"], score, atol=1e-10, rtol=0),
                    "replay",
                    "Prediction mismatch.",
                )
    return {
        "verified": True,
        "ranges": len(ids),
        "signers": source["signers"],
        "replayed": bool(cache),
    }


def check_trials(directory, source, config, records):
    if (directory / "demo.json").exists():
        demo = parse(read(directory / "demo.json"))
        require(
            demo["model"] == config["sha256"] and len(demo["records"]) == 8, "cli", "Invalid demo."
        )
        baseline = {r["id"]: r for r in records}
        for item in demo["records"]:
            record = baseline[item["sha256"]]
            require(
                record["reference"] == item["target"]
                and item["status"] == "uncertain"
                and item["speech"] is False,
                "cli",
                "Unreviewed speech or label mismatch.",
            )
            if "suggested" in record:
                require(
                    record["suggested"] == item["prediction"]["label"], "cli", "Incorrect label."
                )
            if record["score"] and not record["quality"]:
                require(
                    abs(max(record["score"]) - item["prediction"]["score"]) < 1e-10,
                    "cli",
                    "CLI scores differ.",
                )
    if (directory / "browser.json").exists():
        evidence = parse(read(directory / "browser.json"))
        require(
            evidence["model"] == config["sha256"] and len(evidence["outcomes"]) == 3,
            "browser",
            "Invalid UI trace.",
        )
        browser_refs = {r["id"]: r for r in records}
        for row in evidence["outcomes"]:
            ref = browser_refs[row["id"]]
            require(ref["reference"] == row["target"], "browser", "Wrong reference.")
            if "suggested" in ref:
                label = ref["suggested"]
                require(
                    (
                        label.replace("thankyou", "thank you") in row["display"]
                        if label
                        else row["display"] == "No supported reading"
                    ),
                    "browser",
                    "Display mismatch.",
                )
            require(
                not row["confirmed"] and not row["speech"] and row["target"] in (*LABELS, *UNKNOWN),
                "browser",
                "Unexpected review state.",
            )
    if (directory / "correction.json").exists():
        from cadence.captions import vtt

        trace = parse(read(directory / "correction.json"))
        clip = next(row for row in source["clips"] if row["sha256"] == trace["input"])
        cue = trace["cue"]
        require(
            clip["split"] == "test"
            and clip["sign"] == "hello"
            and cue["text"] == "Hello."
            and trace["model"] == config["sha256"]
            and trace["initial_status"] == "uncertain"
            and trace["stale_rejected"] is True
            and trace["prediction"]["label"] is None,
            "correction",
            "Unexpected correction state.",
        )
        require(
            trace["mask_ms"] == [650, 1050]
            and any(
                i["reason"] == "out-of-frame" and i["start"] < 1050 and i["end"] > 650
                for i in trace["issues"]
            ),
            "occlusion",
            "Masked interval absent.",
        )
        confirmation = sha(
            encode({"version": 1, "revision": 1, "source": trace["masked_input"], "cues": [cue]})
        )
        receipt = trace["audio"]
        require(
            trace["confirmed"] == receipt["revision"] == confirmation
            and receipt["parts"][0]["spoken_sha256"] == sha(cue["text"].encode())
            and receipt["parts"][0]["samples"] > 0
            and trace["vtt_sha256"] == sha(vtt([(cue["start"], cue["end"], cue["text"])])),
            "audio",
            "Correction receipt mismatch.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    print(verify(args.cache))
