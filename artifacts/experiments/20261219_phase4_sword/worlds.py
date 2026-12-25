"""Reuse the tested pilot at new indices with a new output directory. All monkeypatches are process local."""

from pathlib import Path
import sys, json, time, gc

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
STUDY = HERE.parent / "20261219_phase4"
sys.path.insert(0, str(STUDY))
import fresh

GROUPS = range(17, 21)
fresh.RUN = RUN
fresh.ROOT = HERE
fresh.GROUPS = GROUPS


def collect():
    mod = fresh.import_module("artifacts.experiments.20261218_phase2.collect")
    mod.RUN = RUN
    mod.T = fresh.N
    mod.range = fresh.series
    mod.main(False)
    hashes = []
    batches = []
    for g in range(21):
        d = RUN if g >= 17 else STUDY / "run" if g >= 13 else fresh.CACHE
        meta = json.loads((d / f"batch{g}.json").read_text())
        hashes += meta["hashes"]
        if g >= 17:
            batches.append({k: meta[k] for k in ["g", "steps", "ends", "offsets", "hashes"]})
    assert len(hashes) == len(set(hashes)) == 504
    (HERE / "acquisition.json").write_text(json.dumps(batches, indent=1) + "\n")
    print("All 504 world layouts distinct")


def init():
    from saccade import model as M

    code = M.shortcut_code

    def fixed(signal, step, k_max):
        if isinstance(signal, int) and signal == 7 and step == 2 and k_max == 8:
            return code(signal, 3, k_max)
        return code(signal, step, k_max)

    M.shortcut_code = fixed
    assert M.shortcut_code(7, 2, 8) == 34


init()


def indices(*args):
    return range(408, 504) if args == (312, 408) else range(*args)


def main():
    from saccade import data as sensor

    for task in sys.argv[1:]:
        if task in ("replay", "features", "grade") and sys.modules.get("replay") is sensor.RP:
            del sys.modules["replay"]
        sys.path.insert(0, str(STUDY))
        tic = time.monotonic()
        if task == "collect":
            collect()
        elif task == "encode":
            fresh.encode()
        elif task == "sites":
            import sites

            sites.range = indices
            sites.run()
        elif task == "replay":
            import replay

            replay.main()
        elif task == "grade":
            import grade

            grade.paired()
        elif task == "features":
            import before

            before.range = lambda *a: GROUPS if a == (13, 17) else range(*a)
            before.extract()
        else:
            raise ValueError(task)
        gc.collect()
        print("done", task, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    main()
