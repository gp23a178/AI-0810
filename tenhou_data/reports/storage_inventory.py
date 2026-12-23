"""Read-only workspace size inventory, excluding symlink targets."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import csv
import heapq
import json
import os
import time


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tenhou_data/reports/storage_inventory"


def main():
    started = time.monotonic()
    directories = {}
    extensions = Counter()
    extension_counts = Counter()
    largest = []
    errors, skipped_links = [], []
    files = 0

    def visit(path):
        nonlocal files
        total = count = 0
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            skipped_links.append(os.path.relpath(entry.path, ROOT))
                        elif entry.is_dir(follow_symlinks=False):
                            child_bytes, child_count = visit(entry.path)
                            total += child_bytes
                            count += child_count
                        elif entry.is_file(follow_symlinks=False):
                            size = entry.stat(follow_symlinks=False).st_size
                            total += size
                            count += 1
                            files += 1
                            relative = Path(entry.path).relative_to(ROOT).as_posix()
                            suffix = Path(entry.name).suffix.lower() or "[no extension]"
                            extensions[suffix] += size
                            extension_counts[suffix] += 1
                            item = (size, relative)
                            if len(largest) < 100:
                                heapq.heappush(largest, item)
                            elif item > largest[0]:
                                heapq.heapreplace(largest, item)
                            if files % 50000 == 0:
                                print(f"Scanned {files:,} files ({time.monotonic()-started:.1f}s)", flush=True)
                    except OSError as error:
                        errors.append(dict(path=entry.path, error=str(error)))
        except OSError as error:
            errors.append(dict(path=str(path), error=str(error)))
        relative = Path(path).relative_to(ROOT).as_posix()
        directories[relative] = dict(path=relative, bytes=total, files=count)
        return total, count

    total, count = visit(ROOT)
    rows = sorted(directories.values(), key=lambda row: row["bytes"], reverse=True)
    summary = dict(root=str(ROOT), recorded_at=datetime.now(timezone.utc).isoformat(),
                   bytes=total, files=count, directories=len(rows),
                   measurement="Sum of logical file lengths; directory totals include descendants; symlink targets excluded; no files deleted.",
                   elapsed_seconds=time.monotonic()-started, errors=errors, skipped_links=skipped_links,
                   top_level=[row for row in rows if row["path"] != "." and "/" not in row["path"]],
                   extensions=[dict(extension=ext, bytes=size, files=extension_counts[ext]) for ext, size in extensions.most_common()],
                   largest_files=[dict(path=path, bytes=size) for size, path in sorted(largest, reverse=True)],
                   directory_sizes=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    with (OUT / "directory_sizes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "bytes", "files"))
        writer.writeheader()
        writer.writerows(rows)
    def compact(row):
        return dict(path=row["path"], GiB=round(row["bytes"]/2**30, 3), files=row.get("files"))
    print(json.dumps(dict(total_GiB=total/2**30, files=count, errors=errors,
                          top_level=[compact(row) for row in summary["top_level"]],
                          main_categories=[compact(row) for row in rows if row["path"].startswith("tenhou_data/") and row["path"].count("/") == 1],
                          experiments=[compact(row) for row in rows if row["path"].startswith("tenhou_data/experiments/") and row["path"].count("/") == 2][:25],
                          largest_files=[compact(row) for row in summary["largest_files"][:15]]), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
