"""Bound the mix needed to restore the old density of intact restarts using v4 TRAIN."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "20261206_pacman_production" / "run" / "train_episodes.jsonl"
BUDGET = 12_802_048
PREVIOUS = 27_813
V4 = 20_123


def main():
    rows = 0
    parent = set()
    windows, deaths, ready, active, pellet, sharp_turn = 0, 0, 0, 0, 0, 0
    length = 96
    play_before, settle_after = 8, 16
    seen = set()
    full = {n: dict(anchors=set(), parents=set(), active=0, turns=0, pellets=0) for n in (96, 112, 128)}
    with TRAIN.open() as f:
        for line in f:
            ep = json.loads(line)
            events = ep["events"]
            for end in events.get("ready_restart", []):
                possible = [d for d in events.get("death", []) if end - d in (40, 41)]
                if not possible:
                    continue
                rows += 1
                death = max(possible)
                if len(ep["views"]) == 1 and death >= 8 and all(x == 0 for x in ep["phase"][death - 8:death]):
                    resumes = [t for t in events.get("play_enter", []) if end < t <= end + 50]
                    if resumes:
                        resume = resumes[0]
                        for count, stats in full.items():
                            start = min(death - 8, len(ep["phase"]) - count)
                            key = ep["views"][0]["asset"], end + ep["views"][0]["begin"]
                            if start < 0 or start + count < resume + 8 or key in stats["anchors"]:
                                continue
                            if not all(q == 0 for q in ep["phase"][resume:resume + 8]):
                                continue
                            stats["anchors"].add(key)
                            stats["parents"].add(ep["parent"])
                            stats["active"] += sum(p == 0 for p in ep["phase"][start:start + count])
                            stats["turns"] += sum(start <= t < start + count for t in events.get("open_junction_legal_turn_executed", []))
                            stats["pellets"] += sum(start <= t < start + count for t in events.get("pellet", []))
                left = min(death - play_before, len(ep["phase"]) - length)
                if left < 0 or left + length <= end + settle_after:
                    continue
                # Translate the event to the original factual asset where this is a contiguous view.
                if len(ep["views"]) != 1:
                    continue
                view = ep["views"][0]
                key = view["asset"], end + view["begin"]
                if key in seen:
                    continue
                seen.add(key)
                parent.add(ep["parent"])
                windows += 1
                right = left + length
                deaths += sum(left <= q < right for q in events.get("death", []))
                ready += sum(left <= q < right for q in events.get("ready_restart", []))
                active += sum(q == 0 for q in ep["phase"][left:right])
                pellet += sum(left <= q < right for q in events.get("pellet", []))
                sharp_turn += sum(left <= q < right for q in events.get("open_junction_legal_turn_executed", []))
    replacement = ((PREVIOUS - V4) / BUDGET) / (1 / length - V4 / BUDGET)
    report = dict(restart_rows_with_clock=rows, windows=windows, parents=len(parent), window_length=length,
                  minimum_frames_before_death=play_before, minimum_frames_after_ready=settle_after,
                  windows_active_fraction=active / (windows * length), pellet_fraction=pellet / (windows * length),
                  legal_open_turn_fraction=sharp_turn / (windows * length), deaths_per_window=deaths / windows,
                  restarts_per_window=ready / windows, hypothetical_fraction_to_match_v2=replacement)
    report["including_play_resumption"] = {}
    for length, stats in full.items():
        windows = len(stats["anchors"])
        report["including_play_resumption"][length] = dict(
            windows=windows, parents=len(stats["parents"]),
            active=stats["active"] / (windows * length), turns=stats["turns"] / (windows * length),
            pellets=stats["pellets"] / (windows * length),
            replacement_fraction=((PREVIOUS - V4) / BUDGET) / (1 / length - V4 / BUDGET))
    (HERE / "run" / "support.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
