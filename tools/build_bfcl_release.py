"""Audit the archived paper stream and build a separate, self-contained data release."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from shark.data.bfcl_source import load_bfcl_pipeline_records
from shark.data.loaders import DEFAULT_BFCL_SEED, load_bfcl_stream
from shark.data.refined_stream import build_update_manifest
from shark.data.stream_builder import build_manifest, load_jsonl, object_sha256


EXPECTED = {
    "train": (140, 513, "bd2680f32fb55106d916fbcd44aabf847f8137a3afb5a2aebc5f0f236b7da944"),
    "validation": (30, 110, "1feaa2ebb38c9e062c429fccfa18ae7c7ed18b41fe2676c0ab338030944c7a07"),
    "heldout": (30, 111, "396da3dc81951b23a8752f3d0f8d6fd2bd869b04c9941e33097e96ba4be064fb"),
}
REFERENCE_COUNTS = [(59, 14, 58), (84, 16, 66), (115, 23, 90), (140, 30, 111)]
UPDATE_ARCHIVES = {3: "coarse", 16: "k5", 76: "k1"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build(split_dir: Path, manifest_dir: Path, raw_dir: Path, license_path: Path,
          output: Path, refined_dir: Path, seed: int = DEFAULT_BFCL_SEED,
          replace: bool = False) -> Path:
    if output.exists() and not replace:
        raise ValueError("Choose a new output directory to avoid overwriting a release")
    if output.exists() and (output.is_symlink() or output.name != "BFCL-stream" or
            json.loads((output / "dataset.json").read_text()).get("name") != "BFCL-stream"):
        raise ValueError("Only the generated BFCL-stream directory can be replaced")
    sources = {split: split_dir / f"{split}.jsonl" for split in EXPECTED}
    records = {split: load_jsonl(path) for split, path in sources.items()}
    for split, (conversations, turns, digest) in EXPECTED.items():
        if sha(sources[split]) != digest:
            raise ValueError(f"The {split} split is not the archived paper file")
        if len(records[split]) != turns or len({r['conversation_id'] for r in records[split]}) != conversations:
            raise ValueError(f"Unexpected {split} counts")
    raw_records = {r.sample_id: r.to_dict() for r in load_bfcl_pipeline_records(raw_dir, "multi_turn_base")}
    normalized = {r["sample_id"]: r for rows in records.values() for r in rows}
    if len(normalized) != sum(len(rows) for rows in records.values()):
        raise ValueError("Sample IDs are not disjoint")
    if set(normalized) != set(raw_records):
        raise ValueError("The split union does not cover raw BFCL v4 multi-turn base")
    for key, value in normalized.items():
        # JSON normalization converts dataclass tuples to the archived list form.
        if value != json.loads(json.dumps(raw_records[key])):
            raise ValueError(f"Adapted record differs from the raw source for {key}")

    manifests = {}
    audit = {"raw_record_match": True, "complete_raw_coverage": True,
             "split_checksums_match_archive": True, "conversation_disjoint": True,
             "split_counts": {s: {"conversations": c, "turns": t} for s, (c, t, _) in EXPECTED.items()},
             "streams": {}}
    for seed in (seed,):
        archive_path = manifest_dir / f"seed-{seed}" / "manifest.json"
        archive = json.loads(archive_path.read_text(encoding="utf-8"))
        manifest = build_manifest(records, sources, phase_count=5, seed=seed)
        for field in ("tool_introduction_phase", "conversation_release", "phases"):
            if manifest[field] != archive[field]:
                raise ValueError(f"Historical stream mismatch for seed {seed}, {field}")
        tools = manifest["tool_introduction_phase"]
        if len(tools) != 128:
            raise ValueError("Paper stream must contain 128 tools")
        previous = set()
        train_seen = set()
        for phase in manifest["phases"]:
            active = set(phase["active_tools"])
            if not previous <= active or set(phase["new_tools"]) != active - previous:
                raise ValueError("Non-additive tool transition")
            previous = active
            new_ids = set(phase["splits"]["train"]["new"]["sample_ids"])
            if new_ids & train_seen:
                raise ValueError("A training turn is replayed across releases")
            train_seen |= new_ids
            for split in records:
                for conversation in phase["splits"][split]["all_seen"]["conversation_ids"]:
                    item = manifest["conversation_release"][split][conversation]
                    if not set(item["required_tools"]) <= active:
                        raise ValueError("Conversation released before its required tools")
        if train_seen != {r["sample_id"] for r in records["train"]}:
            raise ValueError("Some training turns are never released")
        counts = [(len(p["splits"]["train"]["all_seen"]["conversation_ids"]),
                   len(p["splits"]["heldout"]["all_seen"]["conversation_ids"]),
                   len(p["splits"]["heldout"]["all_seen"]["sample_ids"])) for p in manifest["phases"][1:]]
        if ((seed == DEFAULT_BFCL_SEED and counts != REFERENCE_COUNTS)
                or [len(p["active_tools"]) for p in manifest["phases"][1:]] != [52, 77, 103, 128]):
            raise ValueError("Stream counts do not match the paper supplement")
        manifest.pop("manifest_sha256")
        manifest["scope"] = "SHARK continual tool-release protocol derived from BFCL v4 multi-turn base"
        for split in records:
            manifest["sources"][split]["path"] = f"splits/{split}.jsonl"
        manifest["manifest_sha256"] = object_sha256(manifest)
        manifests[seed] = manifest
        audit["streams"][str(seed)] = {"matches_historical_schedule": True,
            "matches_historical_release": True, "matches_paper_counts": True,
            "train_releases_nonoverlapping": True, "required_tools_available": True,
            "active_tool_counts": [52, 77, 103, 128], "checkpoint_counts": counts,
            "historical_manifest_sha256": sha(archive_path)}

    base = manifests[seed]
    variants = {}
    audit["update_settings"] = {}
    for updates, name in UPDATE_ARCHIVES.items():
        variant = build_update_manifest(base, updates)
        archive_path = refined_dir / f"seed-{seed}" / f"{name}.json"
        archived = json.loads(archive_path.read_text(encoding="utf-8"))
        for field in ("tool_introduction_phase", "conversation_release", "phases"):
            if variant[field] != archived[field]:
                raise ValueError(f"Historical {updates}-update stream mismatch for {field}")
        startup_ids = set(base["phases"][1]["splits"]["train"]["all_seen"]["sample_ids"])
        released = set(startup_ids)
        for phase in variant["phases"][1:]:
            ids = set(phase["splits"]["train"]["new"]["sample_ids"])
            if ids & released:
                raise ValueError("A refined update replays Startup or earlier training data")
            released |= ids
            for split in records:
                for conversation in phase["splits"][split]["all_seen"]["conversation_ids"]:
                    required = variant["conversation_release"][split][conversation]["required_tools"]
                    if not set(required) <= set(phase["active_tools"]):
                        raise ValueError("Refined conversation released before required tools")
        if released != {r["sample_id"] for r in records["train"]}:
            raise ValueError("Refinement changed the training population")
        for split in records:
            if variant["phases"][-1]["splits"][split]["all_seen"] != base["phases"][-1]["splits"][split]["all_seen"]:
                raise ValueError("Refinement changed final evaluation coverage")
        variants[updates] = variant
        audit["update_settings"][str(updates)] = {
            "matches_historical_schedule": True, "same_startup_population": True,
            "same_final_population": True, "no_training_replay": True,
            "post_startup_releases": updates,
            "startup_train_turns": len(startup_ids),
            "post_startup_train_turns": len(released - startup_ids),
            "empty_train_releases": sum(not p["splits"]["train"]["new"]["sample_ids"] for p in variant["phases"][1:]),
            "historical_manifest_sha256": sha(archive_path),
        }

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / "splits").mkdir()
    (output / "streams").mkdir()
    for split, source in sources.items():
        shutil.copyfile(source, output / "splits" / source.name)
    write_json(output / "streams" / "base.json", base)
    for updates, variant in variants.items():
        write_json(output / "streams" / f"updates-{updates}.json", variant)
    raw_destination = output / "raw"
    raw_destination.mkdir()
    raw_names = [Path("BFCL_v4_multi_turn_base.json"), Path("possible_answer/BFCL_v4_multi_turn_base.json")]
    raw_names += [Path("multi_turn_func_doc") / path.name for path in sorted((raw_dir / "multi_turn_func_doc").glob("*.json"))]
    for name in raw_names:
        destination = raw_destination / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(raw_dir / name, destination)
    shutil.copyfile(license_path, output / "LICENSE-BFCL.txt")
    (output / "NOTICE.txt").write_text(
        "Derived from the Berkeley Function Calling Leaderboard (BFCL), Gorilla project.\n"
        "Upstream source: https://github.com/ShishirPatil/gorilla\n"
        "Upstream data and schemas retain the accompanying Apache License 2.0.\n"
        "SHARK modifications: conversation-disjoint split, deterministic train-only tool releases,\n"
        "turn-level planning records, and 3/16/76 post-Startup tool-release settings.\n"
        "No endorsement by the BFCL authors is implied.\n", encoding="utf-8")
    write_json(output / "dataset.json", {
        "name": "BFCL-stream", "source_version": "BFCL_v4_multi_turn_base",
        "source_url": "https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard",
        "upstream_identification": "Bundled original BFCL source records",
        "default_seed": seed, "base_stream": "streams/base.json", "raw_phase_count": 5,
        "reference_configuration_count": 1,
        "update_settings": {str(n): f"streams/updates-{n}.json" for n in variants},
        "reported_checkpoints": [{"name": n, "raw_phase": p} for n, p in zip(("Startup", "Inc. 1", "Inc. 2", "Inc. 3"), range(1, 5))],
        "startup_raw_phases": [0, 1], "tool_count": 128,
        "official_bfcl_leaderboard_protocol": False, "learner_raw_replay": False,
    })
    (output / "README.md").write_text(DATA_CARD, encoding="utf-8")
    load_bfcl_stream(output)
    for updates in variants:
        load_bfcl_stream(output, updates=updates)
    archive = output.with_suffix(".zip")
    if archive.exists() and not replace:
        raise ValueError("Release archive already exists")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                handle.write(path, Path(output.name) / path.relative_to(output))
    return archive


DATA_CARD = """# BFCL-stream

Derived from BFCL v4 multi-turn base, not a new raw task corpus
and not the official BFCL leaderboard protocol. No model weights are included.

## Data and release protocol

The frozen conversation split has 140/30/30 train/validation/heldout conversations
and 513/110/111 turns. All 200 original conversations and all 734 adapted turns
are covered. Only one reference configuration is bundled (seed 20260719).
The three update-frequency settings share this same split and Startup population.
The tool schedule is built using training conversations only. A complete
conversation is released only once all tools required across all its reference
turns are available. Reference routes determine eligibility and evaluation.
They must not be placed in a model prompt or used as heldout training targets.

The archive retains five raw phases for schedule provenance. The refined head
experiment merges the first two populations into one Startup of 230 training
turns and 514 reference-prefix rows. It fits this Startup once and reuses the
same state for all granularities. Increments correspond to raw phases 2/3/4.
Active tools at these reported checkpoints are 52/77/103/128.
The stream loader defaults to newly released training data and
cumulative released evaluation data. New conversations can reuse older tools.
No replay means not revisiting prior raw training conversations, not banning
old tools from new tasks.

## Three update-frequency settings

The common Startup is the checkpoint after base phases 0 and 1. Reuse that
checkpoint for every setting rather than fitting another Startup. Post-Startup
releases preserve the original macro-stage boundaries and training-only tool order.

| Updates | New tools per release | Post-Startup tools |
|---|---|---|
| 3 | 25, 26, 25 | 76 |
| 16 | At most 5 | 76 |
| 76 | 1 | 76 |

All variants have the same 230 Startup training turns and the same 283 remaining
training turns. Some releases make no new training conversations eligible. They
remain explicit in the stream. The counts 3/16/76 describe scheduled tool-release
updates, not a promise of that many nonempty fitting batches. Use the actual
current-release reference-prefix targets for this head diagnostic, with no replay.

The original experiment uses discount 0.9 once per nonempty update. An empty
release does not change either head matrix. It does not rescale discount by the
number of releases. Every raw task, split, tool schedule, and release population
is preserved from the actual experiment. The original experiment scripts are
the implementation authority.

## Files

- splits/*.jsonl are byte-identical archived adaptation records.
- streams/base.json retains the five raw phases used to initialize Startup.
- streams/updates-{3,16,76}.json contain the three full continuation schedules.
- raw/ contains original v4 questions, reference calls, initial configurations,
  and schemas needed by the upstream runtime. No raw-data download is needed.
- dataset.json defines the dataset name and reporting checkpoints.

## Loading

Install SHARK, then run `shark-data bfcl --path PATH_TO_THIS_FOLDER --updates 16`.
Use --updates 3 or --updates 76 for the other granularities. Omitting --updates
loads the five raw phases. No three-seed launcher or repeated data copies are bundled.
`load_bfcl_stream(..., updates=16).update_steps()` excludes Startup and returns
only the continuation steps. `.tasks('train', phase)` returns new training turns.
Use `planner_input(record)` to remove references before constructing prompts.

## Metrics and scope

The paper's main continual metric is executor-level conversation exact accuracy.
Head diagnostics use turn-level free-running plan exact. They are not interchangeable.
The stream is an add-only, closed-tool-inventory curriculum with disjoint conversations.
It does not measure unseen tool semantics, arbitrary semantic drift, or tool deletion.
Official execution requires the upstream BFCL runtime and the bundled raw state.

## Attribution and licensing

Source project https://github.com/ShishirPatil/gorilla
Please cite the BFCL work and SHARK when using this derived protocol. See
LICENSE-BFCL.txt and NOTICE.txt. Changes concern partitioning, release scheduling,
and serialization. Upstream tasks and tool schemas retain their original license.
The original upstream Git revision was not retained in the archived data snapshot.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--refined-manifests", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_BFCL_SEED)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--license", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("release_assets/BFCL-stream"))
    parser.add_argument("--replace", action="store_true", help="Replace the generated BFCL-stream package")
    args = parser.parse_args()
    archive = build(args.splits, args.manifests, args.raw, args.license, args.output,
                    args.refined_manifests, args.seed, args.replace)
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size}))


if __name__ == "__main__":
    main()
