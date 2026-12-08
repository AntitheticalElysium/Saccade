"""CPU comparison of frozen-percept display reads. Writes measurements only."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D, model as M


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
V1 = EXPERIMENTS / "20261204_ap1p_world_test"
JUDGE = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
ARMS = {"tile_mse": (False, False), "spatial_mse": (True, False), "spatial_edges": (True, True)}


def checkpoint(experiment, subdir):
    return torch.load(EXPERIMENTS / experiment / subdir / "ckpt_10.pt",
                      map_location="cpu", weights_only=False, mmap=True)


def load_module(module, saved, name):
    module.load_state_dict({k.removeprefix(name + "."): v for k, v in saved["model"].items() if k.startswith(name + ".")})
    return module.eval()


def feature_grid(p, g, v, fix):
    cells = M.window(fix)
    sharp = g.new_zeros((len(g), 81, g.shape[-1] + 1)).scatter_(
        1, cells[..., None].expand(-1, -1, g.shape[-1] + 1), F.pad(g, (0, 1), value=1))
    xy = torch.linspace(-1, 1, 9)
    xy = torch.stack(torch.meshgrid(xy, xy, indexing="ij"), -1).reshape(1, 81, 2).expand(len(p), -1, -1)
    return torch.cat([p, sharp, v[:, None, :].expand(-1, 81, -1), xy], -1).transpose(1, 2).reshape(len(p), -1, 9, 9)


def choose_frames(episode, count, rng):
    return np.sort(rng.choice(np.arange(1, episode.T + 1), min(count, episode.T), replace=False))


def paired_pixels(ep, times, cell, with_previous):
    if ep.store:
        resize = lambda f: cv2.resize(f, (9 * cell, 9 * cell), interpolation=cv2.INTER_AREA)
        current = np.stack([D.frames_of(ep, t, t)[0] for t in times])
        previous = np.stack([resize(D.frames_of(ep, t - 1, t - 1)[0]) for t in times]) if with_previous else None
        return current, np.stack([resize(f) for f in current]), previous
    frames = D.episode_fields(ep)["observations"].numpy()
    return frames[times], frames[times], frames[times - 1] if with_previous else None


def stack_parts(parts):
    p, g, v, fix = (torch.as_tensor(np.concatenate([part[name] for part in parts])) for name in "pgvf")
    return p.float(), g.float(), v.float(), fix.long()


@torch.inference_mode()
def panel(saved, split, domain, rng, cell, motion=False):
    episodes = D.load_split(saved["cfg"])[split]
    evaluate = split == "dev"
    if domain == "pacman":
        archive = np.load(V1 / "run" / "decoder" / f"features_{split}.npz")
        offsets = archive["offsets"]
        episodes = episodes[:len(offsets) - 1]
        np.testing.assert_array_equal(D.frame_offsets(episodes), offsets)
        feature = {k: archive[k] for k in "pgvf" + ("b" if evaluate else "")}
        archive.close()
    else:
        perception = load_module(M.Perception(saved["cfg"]), saved, "perception")
        episodes = [ep for ep in episodes if ep.T >= 96]
        episodes = [episodes[i] for i in sorted(rng.choice(len(episodes), 16 if evaluate else 48, replace=False))]
    parts, image, reduced, previous, episode_index = [], [], [], [], []
    for i, ep in enumerate(episodes):
        times = choose_frames(ep, 96 if evaluate else 144, rng)
        frame, rgb, prev = paired_pixels(ep, times, cell, evaluate or motion)
        if domain == "pacman":
            z = {k: data[offsets[i] + times] for k, data in feature.items()}
        else:
            fixes = torch.as_tensor(D.fixation_prior(rng, (len(frame),)))
            p, g, v = perception(torch.from_numpy(frame), fixes).parts()
            z = dict(zip("pgvf", (p.numpy(), g.numpy(), v.numpy(), fixes.numpy())))
        parts.append(z)
        reduced.append(rgb)
        if evaluate:
            image.append(frame)
            previous.append(prev)
            episode_index.extend([i] * len(times))
        elif motion:
            previous.append(np.abs(rgb.astype(np.int16) - prev).mean(axis=-1).round().astype(np.uint8))
    grid = feature_grid(*stack_parts(parts)).clone()
    target = torch.from_numpy(np.concatenate(reduced)).permute(0, 3, 1, 2).float().div_(255)
    metadata = None
    if evaluate:
        metadata = dict(image=np.concatenate(image), previous=np.concatenate(previous), episodes=np.array(episode_index),
                        features=parts)
    elif motion:
        metadata = torch.from_numpy(np.concatenate(previous))
    return grid, target, metadata


class Decoder(nn.Module):
    def __init__(self, channels, cell, spatial):
        super().__init__()
        width = 96
        self.proj = nn.Conv2d(channels, width, 1)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1, groups=width) if spatial else nn.Identity(),
                          nn.Conv2d(width, width, 1), nn.GELU()) for _ in range(2)
        ])
        self.rgb = nn.Sequential(nn.Conv2d(width, 3 * cell ** 2, 1), nn.PixelShuffle(cell))

    def forward(self, x):
        x = self.proj(x)
        for layer in self.layers:
            x = x + layer(x)
        return self.rgb(x)


def edge_error(delta):
    return (delta.diff(dim=-1).abs().mean() + delta.diff(dim=-2).abs().mean()) / 2


def train(inputs, targets, cell, spatial, edges, change=None):
    torch.manual_seed(20261205)
    rng = np.random.default_rng(20261205)
    reader = Decoder(inputs.shape[1], cell, spatial)
    opt = torch.optim.AdamW(reader.parameters(), lr=0.001)
    for _ in range(1000):
        batch = rng.integers(len(inputs), size=12)
        delta = reader(inputs[batch]) - targets[batch]
        loss = delta.square().mean()
        if edges:
            loss = loss + edge_error(delta)
        if change is not None:
            weights = change[batch].float()
            weighted = (delta.square().mean(1) * weights).sum() / weights.sum().clamp_min(1)
            loss = (loss + weighted) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return reader.eval()


def judge_pos(frame):
    pos = JUDGE.pacman(frame)
    return (np.nan, np.nan) if pos is None else pos[:2]


@torch.inference_mode()
def measure(pred, y, metadata, domain, row):
    prev = torch.from_numpy(metadata["previous"]).permute(0, 3, 1, 2).float().div_(255)
    changed = (y - prev).abs().amax(dim=1) > 32 / 255
    square = (pred - y).square().mean(dim=1)
    row.update(mse=float(square.mean()), changed_mse=float(square[changed].mean()),
               edge_mae=float(edge_error(pred - y)))
    if domain == "pacman":
        truth = np.array([judge_pos(frame) for frame in metadata["image"]])
        images = (pred * 255).round().byte().permute(0, 2, 3, 1).numpy()
        native = metadata["image"].shape[1]
        xy = np.array([judge_pos(cv2.resize(frame, (native, native), interpolation=cv2.INTER_LINEAR)) for frame in images])
        valid = np.isfinite(truth[:, 0])
        distance = np.linalg.norm(xy[valid] - truth[valid], axis=1)
        episodes = metadata["episodes"][valid]
        row.update(player_visible=int(valid.sum()), player_found=float(np.isfinite(distance).mean()),
                   player_within_8px=float((distance <= 8).mean()),
                   per_episode_hits=[int((distance[episodes == e] <= 8).sum()) for e in np.unique(episodes)],
                   per_episode_visible=[int((episodes == e).sum()) for e in np.unique(episodes)])
    return row


@torch.inference_mode()
def native_predictions(saved, parts, size):
    tsp = load_module(M.TSP(saved["cfg"]), saved, "tsp")
    pix = load_module(M.PixelDecoder(saved["cfg"]), saved, "pixels")
    out = []
    for part in parts:
        p, g, v, fix = stack_parts([part])
        b = torch.from_numpy(part["b"]).float()
        cells = M.window(fix)
        coarse = pix.mean(tsp.predict(b, p, v, torch.arange(81).expand(len(p), -1)))
        sharp = pix.mean(tsp.reconstruct(g, v, cells))
        rgb = coarse.scatter(1, cells[..., None].expand_as(sharp), sharp)
        rgb = rgb.reshape(len(p), 9, 9, 32, 32, 3).permute(0, 5, 1, 3, 2, 4).reshape(-1, 3, 288, 288)
        out.append(F.interpolate((rgb.clamp(-1, 1) + 1) * 0.5, (size, size), mode="area"))
    return torch.cat(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion", action="store_true", help="Test the generic motion-weighted objective")
    motion = parser.parse_args().motion
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.mkldnn.deterministic = True
    report = {}
    cases = {"pacman": ("20261203_ap1_pacman", "run/world", 24), "craftax": ("20261116_p15", "run", 7)}
    for domain, (experiment, subdir, cell) in cases.items():
        saved = checkpoint(experiment, subdir)
        train_x, train_y, change = panel(saved, "train", domain, np.random.default_rng(1210), cell, motion=motion)
        x, y, metadata = panel(saved, "dev", domain, np.random.default_rng(1211), cell)
        row = dict(train_frames=len(train_x), dev_frames=len(x), dev_episodes=len(metadata["features"]))
        if domain == "pacman" and not motion:
            row["resized_target"] = measure(y, y, metadata, domain, {})
            row["native_tsp"] = measure(native_predictions(saved, metadata["features"], cell * 9), y, metadata, domain, {})
        print(domain, len(train_x), len(x), flush=True)
        arms = {"spatial_motion": (True, False)} if motion else ARMS
        for name, (spatial, edges) in arms.items():
            start = perf_counter()
            reader = train(train_x, train_y, cell, spatial, edges, change)
            with torch.inference_mode():
                pred = torch.cat([reader(batch).clamp(0, 1) for batch in x.split(24)])
            row[name] = measure(pred, y, metadata, domain,
                                dict(params=sum(p.numel() for p in reader.parameters()), seconds=perf_counter() - start))
            print(domain, name, row[name], flush=True)
        report[domain] = row
        name = "motion.json" if motion else "compare.json"
        (HERE / name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
