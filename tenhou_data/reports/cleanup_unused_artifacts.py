"""Explicit inventory-based cleanup authorized on 2026-12-23.

Preserves the matched comparison, current GUI model, shared training arrays,
source/experiment records, Git history and original game archives.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(os.path.abspath(__file__)).parents[2]
OUT = ROOT / "tenhou_data/reports/cleanup_20261223"
PLAN = OUT / "plan.json"
SCOPES = ("tenhou_data/experiments", "tenhou_data/models")
RETAIN = (
    "tenhou_data/experiments/plain_river1000_20261222",
    "tenhou_data/experiments/candidate_suite500/models/calibrated/suit",
)
SHARED = {
    f"tenhou_data/experiments/riichi_anchor1000_20261221/cache/{role}/{key}.npy"
    for role in ("train", "development") for key in ("x", "extra", "y", "game")
}
ORIGINAL_SUFFIXES = {".zip", ".gz", ".xml", ".mjlog", ".bz2", ".xz", ".7z"}
MODEL_SUFFIXES = {".keras", ".h5", ".hdf5", ".pb", ".index", ".ckpt", ".pt", ".pth", ".safetensors"}
GENERATED_CSV_DIRS = {"converted", "converted_extra", "candidate_data"}
GENERATED_NAMES = {"cache", "feature_cache", "calibration_cache", "predictions", "probabilities", "scores"}
CURRENT_FILES = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def within(relative, base):
    return relative == base or relative.startswith(base + "/")


def safe_file(relative):
    # Check both lexical and resolved paths before every unlink; never recurse-delete.
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Invalid relative path: {relative}")
    path = ROOT / relative
    # snapshot() rejects reparse points at every component, including directories.
    # Normalize the joined absolute path without unsupported WSL handle queries.
    resolved = Path(os.path.abspath(path))
    if not resolved.is_relative_to(ROOT) or resolved == ROOT:
        raise ValueError(f"Outside workspace: {resolved}")
    if relative not in CURRENT_FILES:
        raise ValueError(f"Target absent from verified regular-file inventory: {relative}")
    if not any(within(relative, scope) for scope in SCOPES):
        raise ValueError(f"Outside explicit cleanup scopes: {relative}")
    if any(within(relative, keep) for keep in RETAIN) or relative in SHARED:
        raise ValueError(f"Protected target: {relative}")
    if path.suffix.lower() in ORIGINAL_SUFFIXES:
        raise ValueError(f"Original game/archive rejected: {relative}")
    return path


def category(relative):
    if any(within(relative, keep) for keep in RETAIN) or relative in SHARED:
        return None
    path = Path(relative)
    suffix = path.suffix.lower()
    if suffix in ORIGINAL_SUFFIXES:
        return None
    if suffix in MODEL_SUFFIXES or ".data-" in path.name:
        return "retired_model_weights"
    if path.name == "checkpoint" and any("checkpoint" in part for part in path.parts):
        return "retired_checkpoint_pointer"
    if suffix in {".npy", ".npz"}:
        if any(part in {"predictions", "probabilities", "scores"} for part in path.parts) or "prediction" in path.name:
            return "past_predictions"
        return "derived_array_cache"
    if suffix == ".csv" and any(part in GENERATED_CSV_DIRS for part in path.parts):
        # Keep split/selection manifests even when stored beside converted data.
        if any(word in path.name.lower() for word in ("selected", "games", "manifest", "split", "index")):
            return None
        return "derived_csv_cache"
    if suffix in {".pkl", ".pickle", ".arrow", ".parquet"} and any(part in GENERATED_NAMES for part in path.parts):
        return "derived_array_cache"
    if suffix == ".pyc":
        return "python_bytecode_cache"
    return None


def snapshot():
    """Use cached directory-entry metadata; full-path stat is slow on WSL shares."""
    result = {}

    def visit(base):
        with os.scandir(base) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if entry.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise RuntimeError(f"Reparse point in workspace: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    visit(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    relative = Path(entry.path).relative_to(ROOT).as_posix()
                    result[relative] = dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns)
    visit(ROOT)
    CURRENT_FILES.clear()
    CURRENT_FILES.update(result)
    return result


def prepare():
    if PLAN.exists():
        raise RuntimeError("Plan already exists; use --apply to execute the recorded plan.")
    targets, root_bytes, scanned = [], 0, 0
    originals, sources, protected = {}, {}, {}
    print("Reading directory-entry inventory", flush=True)
    before = snapshot()
    print(f"Inventoried {len(before):,} regular files; recording protected hashes", flush=True)
    for relative, metadata in before.items():
        path = ROOT / relative
        if within(relative, "tenhou_data/reports/cleanup_20261223"):
            continue
        stat = metadata
        scanned += 1
        if scanned % 3000 == 0:
            print(f"Inventoried {scanned:,} files; {len(targets):,} cleanup candidates", flush=True)
        root_bytes += stat["bytes"]
        if within(relative, ".git") or within(relative, "tenhou_data/archives") or path.suffix.lower() in ORIGINAL_SUFFIXES:
            originals[relative] = stat
        if path.suffix.lower() in {".py", ".js", ".ts", ".cjs"}:
            sources[relative] = digest(path)
        if any(within(relative, keep) for keep in RETAIN) or relative in SHARED:
            protected[relative] = dict(**stat, sha256=digest(path))
        if any(within(relative, scope) for scope in SCOPES):
            kind = category(relative)
            if kind:
                safe_file(relative)
                targets.append(dict(path=relative, category=kind, **stat))
    for relative in SHARED:
        if relative not in protected:
            raise RuntimeError(f"Required shared training array missing: {relative}")
    for keep in RETAIN:
        if not any(within(relative, keep) for relative in protected):
            raise RuntimeError(f"Required retained tree missing: {keep}")
    assert all(not any(within(target["path"], keep) for keep in RETAIN) for target in targets)
    plan = dict(created_at=now(), root=str(ROOT), before_bytes=root_bytes,
                retain_trees=list(RETAIN), shared_arrays=sorted(SHARED),
                preserved_original_and_git_metadata=originals,
                protected_file_hashes=protected, source_hashes=sources,
                targets=sorted(targets, key=lambda row: row["path"]),
                target_bytes=sum(row["bytes"] for row in targets),
                authorization="User requested removal of unused caches, past models and predictions while retaining matched comparison, GUI dependencies, Git history and original games.")
    save(PLAN, plan)
    assert json.loads(PLAN.read_text(encoding="utf-8")) == plan
    totals = defaultdict(lambda: dict(bytes=0, files=0))
    for row in targets:
        totals[row["category"]]["bytes"] += row["bytes"]
        totals[row["category"]]["files"] += 1
    save(OUT / "summary_before.json", dict(before_bytes=root_bytes, target_bytes=plan["target_bytes"],
                                           targets=len(targets), categories=dict(totals)))
    print(json.dumps(dict(plan=str(PLAN), before_GiB=root_bytes/2**30,
                          target_GiB=plan["target_bytes"]/2**30, target_files=len(targets),
                          protected_files=len(protected), categories=dict(totals)), ensure_ascii=False, indent=2), flush=True)


def verify_preserved(plan, current):
    for relative, expected in plan["protected_file_hashes"].items():
        path = ROOT / relative
        if relative not in current or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Protected comparison/GUI/shared file changed: {relative}")
    for relative, expected in plan["source_hashes"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source file changed: {relative}")
    for relative, expected in plan["preserved_original_and_git_metadata"].items():
        if current.get(relative) != expected:
            raise RuntimeError(f"Git or original archive metadata changed: {relative}")


def apply():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if plan["root"] != str(ROOT):
        raise RuntimeError("Workspace root differs from recorded plan.")
    if (OUT / "completed.json").exists():
        raise RuntimeError("Cleanup already completed; refusing to repeat.")
    current = snapshot()
    verify_preserved(plan, current)
    # Validate the entire exact file allowlist before performing any deletion.
    for row in plan["targets"]:
        path = safe_file(row["path"])
        if current.get(row["path"]) != {key: row[key] for key in ("bytes", "mtime_ns")}:
            raise RuntimeError(f"Target changed after inventory: {row['path']}")
        if category(row["path"]) != row["category"]:
            raise RuntimeError(f"Target no longer matches rule: {row['path']}")
    deleted_bytes = deleted_files = 0
    with (OUT / "deleted_files.jsonl").open("x", encoding="utf-8") as audit:
        for row in plan["targets"]:
            path = safe_file(row["path"])
            path.unlink()
            audit.write(json.dumps(row, ensure_ascii=False) + "\n")
            deleted_bytes += row["bytes"]
            deleted_files += 1
            if deleted_files % 500 == 0:
                audit.flush()
                print(f"Deleted {deleted_files:,} files, {deleted_bytes/2**30:.3f} GiB", flush=True)
    after = snapshot()
    verify_preserved(plan, after)
    for row in plan["targets"]:
        if row["path"] in after:
            raise RuntimeError(f"Deletion verification failed: {row['path']}")
    after_bytes = sum(row["bytes"] for row in after.values())
    result = dict(completed_at=now(), deleted_files=deleted_files, deleted_bytes=deleted_bytes,
                  before_bytes=plan["before_bytes"], after_bytes=after_bytes,
                  protected_hashes_verified=len(plan["protected_file_hashes"]),
                  source_hashes_verified=len(plan["source_hashes"]),
                  git_and_original_metadata_verified=len(plan["preserved_original_and_git_metadata"]),
                  no_recursive_directory_deletion=True)
    save(OUT / "completed.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    arguments = parser.parse_args()
    apply() if arguments.apply else prepare()
