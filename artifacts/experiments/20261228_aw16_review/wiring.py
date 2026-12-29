"""Check which loss a copied trainer actually calls. No call to a GPU or trainer."""

from pathlib import Path
import sys, os, tempfile, inspect, json

HOME = Path(__file__).parent.resolve()
A = HOME.parent / "20261228_aw16_motor"
sys.path.insert(0, str(A))
from aw16 import TR, torch
from variants import replacement, install
from runtime import optimized
import train as process
from round_guard import verify, save_manifest

assert Path(process.__file__).parent == A and not torch.cuda.is_available()


def same(f):
    return inspect.unwrap(f).__globals__["p1_losses"]


def short():
    line = next(
        l
        for l in inspect.getsource(TR.p1).splitlines()
        if l.startswith('    t0, u0 = time.time(), st["update"]')
    )
    return replacement(
        TR.p1, [(line, "    if latest.exists(): same(snapshot())\n" + line)], same=lambda x: None
    )


def run():
    original = TR.p1_losses
    early_1 = short()
    early_2 = process.trainer()
    with install("bmm+record+rng+refresh"), optimized("pair+nograd+memo"):
        new = TR.p1_losses
        assert new is not original
        holds = dict(
            original_drill_uses_fast=same(early_1) is new,
            early_aw_copy_uses_fast=same(early_2) is new,
            corrected_drill_uses_fast=same(short()) is new,
            actual_training_lookup_is_fast=same(TR.p1) is new,
            current_aw_uses_fast=same(process.trainer()) is new,
        )
        assert list(holds.values()) == [False, False, True, True, True]
    assert TR.p1_losses is original
    # Use the actual structure of a closed parent, but no real generated round directory.
    root = HOME.parents[2]
    ck = torch.load(
        root / "artifacts/saccade_ap16_maze/p1_world1/whole_02.pt",
        mmap=True,
        weights_only=False,
        map_location="cpu",
    )
    with tempfile.TemporaryDirectory(dir=HOME / "run") as dir:
        here = Path(dir)
        ready = here / "latest.pt"
        folder = here / "round-01"
        folder.mkdir()
        torch.save(
            dict(provenance=ck["provenance"], state=dict(update=5200, began=5000), streams=dict(rounds=[])),
            ready,
        )
        spec = dict(every=200, rounds=14)
        source = verify(ready, here, spec, 1)
        assert source["at"] == 200
        torch.save([torch.ones(3)], folder / "games.pt")
        torch.save([torch.zeros(3)], folder / "facts.pt")
        save_manifest(folder, source)
        assert verify(ready, here, spec, 1) is None
    holds["metadata_round_trip"] = True
    holds["subset"] = "bmm+record+rng+refresh and pair+nograd+memo on CPU"
    print(holds)
    (HOME / "wiring.json").write_text(json.dumps(holds, indent=1) + "\n")


if __name__ == "__main__":
    run()
