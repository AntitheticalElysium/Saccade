"""Link the independent restored private learners to the smaller evaluation file."""

from context import np, torch, DIR, TR, identity, fingerprint, save
import json, sys
import stage


def verify(tag):
    directory = stage.RECOVERY / stage.args_valid(tag)
    targets = DIR / tag
    state = stage.checkpoint(directory / "latest.pt")
    snap = stage.checkpoint(targets / "actors.pt")
    header = snap["origin"]
    proof = json.loads((directory / "restore_1250.json").read_text())
    assert proof["turn"] == 1250 == state["aw1"]["turn"] == header["turn"]
    assert proof["code"] == header["code"] == identity()
    read = lambda p: [json.loads(q) for q in p.read_text().splitlines()]
    src = read(directory / "log.jsonl")
    assert src == read(targets / "log.jsonl") and len(src) == 1250
    assert state["state"] == snap["state"] and state["state"]["frames"] == 26880000
    assert src[-1]["digest"] == proof["tape"] == header["tape_sha256"]
    assert src[-1]["lessons"] == proof["lessons"] == header["lesson_sha256"]
    assert src[-1]["labels"] == proof["labels"] == header["labels"]
    assert tuple(snap["actors"]) == stage.EXPANDED
    assert fingerprint(snap["model"]) == proof["proof"]["model"]
    trained = state["aw1"]["learners"]
    assert fingerprint(trained) == proof["proof"]["actor"]
    assert sorted(trained["agents"]) == sorted(snap["actors"])
    assert all(fingerprint(v) == fingerprint(trained["agents"][k]) for k, v in snap["actors"].items())
    saved = snap["fixation_controller"]
    for k, v in saved.items():
        assert fingerprint(v) == fingerprint(state["fixation_controller"][k])
    assert saved["served_version"] == 0
    assert not torch.cuda.is_initialized()
    take = [q for q in src if q["checked"]]
    assert [q["turn"] for q in take] == [1, 2] + list(range(129, 1251, 128))
    summary = dict(
        label_count=header["labels"],
        restored=proof,
        actors=list(snap["actors"]),
        model=TR.file_sha256(targets / "actors.pt"),
        recovery=TR.file_sha256(directory / "latest.pt"),
        visits=[q["turn"] for q in take],
        training_dates=[src[0]["utc"], src[-1]["utc"]],
        memory=max(s["memory"] for s in src),
        duration_seconds=sum(s["elapsed"] for s in src),
        median_step=np.median([s["elapsed"] for s in src[8:]]),
    )
    print(tag, proof["turn"], proof["eye"], len(snap["actors"]), summary["model"], flush=True)
    save(tag + "_verified", summary)


if __name__ == "__main__":
    verify(sys.argv[1])
