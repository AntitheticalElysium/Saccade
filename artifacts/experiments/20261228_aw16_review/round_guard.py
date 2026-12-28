"""AW1.6 launch guard. Validate ordinary restart cases before a stale round can be replayed."""

from pathlib import Path
import hashlib
import json


def require(ok, label):
    if not ok:
        raise RuntimeError(f"AW1.6 round check failed for {label}")


def sha(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_manifest(folder, source):
    """Publish last, by rename, only when both the recorded walk and its labels exist."""
    meta = dict(shards=[dict(file="games.pt")])
    if source is not None:
        meta.update(source=source, digests={k: sha(folder / k) for k in ("games.pt", "facts.pt")})
    tmp = folder / ".complete.tmp"
    tmp.write_text(json.dumps(meta, sort_keys=True))
    tmp.replace(folder / "manifest.json")


def verify(latest, own, plan, stage=None):
    """At entry to the launcher, and before an actual round. CPU only. Source for a pending play."""
    import torch

    if not latest.exists():
        require(stage is None and not any(own.glob("round-*")), "fresh run")
        return None
    ck = torch.load(latest, weights_only=False, map_location="cpu", mmap=True)
    st = ck["state"]
    provenance = ck["provenance"]
    update = st["update"] - st["began"]
    every, limit = plan["every"], plan["rounds"]
    joined = ck["streams"]["rounds"]
    which = lambda k: own / f"round-{k:02d}"
    # The checkpoint at k * every is made BEFORE playing round k.
    n = min(limit, max(0, (update - 1) // every))
    require(joined == [str(which(k)) for k in range(1, n + 1)], "saved stream order")
    allowed = min(limit, update // every)
    require(
        not set(own.glob("round-*")) - {which(k) for k in range(1, allowed + 1)}, "unexpected round directory"
    )
    run_key = hashlib.sha256(json.dumps(provenance, sort_keys=True, default=str).encode()).hexdigest()
    for k in range(1, allowed + 1) if stage is None else [stage]:
        require(0 < k <= allowed, "play ahead of trainer")
        folder = which(k)
        mark = folder / "manifest.json"
        source = dict(run=run_key, round=k, at=k * every)
        if k > n:
            source["actor"] = sha(latest)
        if not mark.is_file():
            require(k > n and update == k * every, "missing consumed round")
            if stage is not None:
                return source
            continue
        row = json.loads(mark.read_text())
        require(row["shards"] == [dict(file="games.pt")], mark)
        require(all(row["source"].get(name) == v for name, v in source.items()), mark)
        require(len(row["source"]["actor"]) == 64, mark)
        for name in ("games.pt", "facts.pt"):
            file = folder / name
            require(file.is_file() and sha(file) == row["digests"][name], file)
    return None


if __name__ == "__main__":
    from aw16 import BASE, OWN, SET

    verify(BASE / "latest.pt", OWN, SET["own_games"])
