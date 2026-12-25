"""Same paired visual exposure check as the preceding study. This time access is on percept tokens."""

from prepare import R, P, DEV, cache, I, np, torch
import study as S
import visual as V
from pathlib import Path
import tempfile, inspect


@torch.no_grad()
def collect():
    m = I.model("control", DEV)
    d = S.dataset(m, 37, 41)
    for mode, tag in [
        ("native", "percept"),
        ("all", "percept"),
        ("none", "percept+none"),
        ("latent", "percept+latent"),
        ("fixed", "percept+balanced"),
        ("general", "percept+latent+balanced"),
        ("matched", "percept+none+balanced"),
    ]:
        net = S.Read(tag).eval().to(DEV)
        net.load_state_dict(
            torch.load(S.path(tag, 53782).with_suffix(".pt"), map_location=DEV, weights_only=True)
        )
        ctrl = "base" if mode == "native" else "intact"
        # Never expose a percept or command at the target. These are action-token states for the next time.
        h = S.run_epoch(m, net, d, ctrl, keep=True)
        assert h.shape == (96, 5000, 256) and np.isfinite(h).all()
        np.save(V.cache / f"prior_{mode}.npy", h)
        print(mode, float(h.std()), flush=True)
        del h


def main():
    V.R = R
    V.beliefs = collect
    # Same original visual code, add one consumer arm and its contrasts.
    V.modes = ("native", "all", "none", "latent", "fixed", "general", "matched")
    replay = inspect.getsource(V.run)
    assert replay.count("5, 3)") == 1
    replay = replay.replace("5, 3)", "5, len(modes))")
    grade = inspect.getsource(V.summarise)
    assert grade.count("(2, 0), (1, 2)") == 1
    grade = grade.replace(
        "(2, 0), (1, 2)", "(2, 0), (1, 2), (3,0), (3,1), (3,2),(4,0),(5,0),(6,0),(5,4),(5,6),(4,6)"
    )
    exec(compile(grade + "\n" + replay, "<paired visual transfer>", "exec"), V.__dict__)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="memory-visual-") as tmp:
        V.cache = Path(tmp)
        V.run()
    # Same five windows and world IDs. Guard against accidental offset changes.
    a = np.load(P / "20261221_ap1_decision/safety_samples.npz")
    b = np.load(R / "safety_samples.npz")
    for key in ["worlds", "offset"]:
        np.testing.assert_array_equal(a[key], b[key])
    repl = {}
    for k in ["periphery", "light", "fine"]:
        repl[k] = float(b[k][:, :, 0].mean() / a[k][:, :, 0].mean() - 1)
    S.save("visual_replay", repl)
    print(repl)


if __name__ == "__main__":
    main()
