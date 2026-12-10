"""Move verified inactive, interrupted Git staging files off memory-backed /tmp."""
import json
import os
import re
import shutil
import time
from pathlib import Path

archive = Path(__file__).resolve().parent / "tmp-git-staging"
uid = os.getuid()
cut = time.time() - 3600
candidates = {}
for p in Path("/tmp").glob("tmp.*"):
    if p.is_symlink() or not p.is_dir() or p.stat().st_uid != uid:
        continue
    if {q.name for q in p.iterdir()} != {"index", "index.lock", "objects"}:
        continue
    if not (p / "index.lock").is_file() or (p / "index.lock").stat().st_size:
        continue
    files = list(p.rglob("*"))
    if any(q.is_symlink() or q.stat().st_mtime > cut or q.stat().st_uid != uid for q in (p, *files)):
        continue
    if not any(q.is_file() and re.fullmatch(r"objects/pack/tmp_pack_[A-Za-z0-9]+", str(q.relative_to(p))) for q in files):
        continue
    if not all(q.is_dir() or re.fullmatch(r"(index(?:\.lock)?|objects/pack/tmp_pack_[A-Za-z0-9]+|objects/[0-9a-f]{2}/[0-9a-f]{38,62})",
                                       str(q.relative_to(p))) for q in files):
        continue
    size = sum(q.stat().st_blocks * 512 for q in files if q.is_file())
    if size >= 100 * 2**20:
        candidates[p] = size

live = set()
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        if proc.stat().st_uid != uid or int(proc.name) == os.getpid():
            continue
        comm = (proc / "comm").read_text().strip()
        refs = [(proc / "cmdline").read_bytes()]
        try:
            refs.append((proc / "environ").read_bytes())
            fd_paths = list((proc / "fd").iterdir())
        except PermissionError:
            if comm == "git" or comm.startswith("git-"):
                raise
            fd_paths = []
        for ref in [proc / "cwd", *fd_paths]:
            try:
                refs.append(os.fsencode(os.readlink(ref)))
            except (FileNotFoundError, PermissionError):
                continue
        for p in candidates:
            if any(os.fsencode(p) in value for value in refs):
                live.add(p)
    except (FileNotFoundError, ProcessLookupError):
        continue
archive.mkdir(parents=True, exist_ok=True)
report = archive.parent / "tmp-git-staging.json"
rows = json.loads(report.read_text()) if report.exists() else []
for p, size in sorted(candidates.items()):
    dst = archive / p.name
    if p in live or dst.exists() or p.stat().st_mtime > cut:
        continue
    shutil.move(p, dst)
    rows.append({"previous_path": str(p), "archived_path": str(dst), "bytes": size})
    report.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"archived {p.name}  {size / 2**30:.2f} GiB", flush=True)
print(f"Archived total {sum(r['bytes'] for r in rows) / 2**30:.2f} GiB. Live candidates left in place: {len(live)}.", flush=True)
