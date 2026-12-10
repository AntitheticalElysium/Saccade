"""Draw the matched frozen replays in the original renderer and encode them side by side."""
import argparse
import json
import subprocess

import cv2
import numpy as np

from artifacts.pacman_display.remake import Remake
from artifacts.pacman_display.state import Scene

from .replay import RUN
from .readers import RefitReader


def load_scene(panel, segment):
    label, mode = panel
    base = RUN / label
    info = json.loads((base / (mode + '.json')).read_text())
    reader = RefitReader(base / 'reader.pt')
    if reader.world_sha256 != info['checkpoint_sha256']:
        raise ValueError('A panel has a mismatched reader')
    spec = info['rows'][segment]
    with np.load(base / f'{mode}-{segment}.npz') as data:
        initial = reader.read(data['initial'][None])[0]
        reads = reader.read(data['periphery'], previous=initial['pac'])
        scene = Scene(spec['level'], spec['initial_score'])
        states = [scene.step(initial)] + [scene.step(r, s) for r, s in zip(reads, data['rewards'])]
        keys = data['keys'].tolist()
    return spec, keys, states


def caption(canvas, line, at, scale=.48, color=(215, 231, 244)):
    cv2.putText(canvas, line, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def compose(frame, title, label, footer, end):
    out = np.full((340, 224, 3), (13, 18, 29), np.uint8)
    out[33:321] = frame
    caption(out, title, (8, 14), .48)
    caption(out, label, (8, 27), .38, (120, 178, 200))
    caption(out, footer, (8, 334), .41)
    if end:
        cv2.rectangle(out, (31, 166), (193, 195), (13, 18, 29), -1)
        caption(out, 'Dream ended', (64, 185), .55, (245, 187, 111))
    return out


def videos(panels, segments, out):
    inline_titles = {'step500': '500 updates', 'step2000': '2,000 updates', 'step2500': '2,500 updates'}
    labels = {'uniform': 'Uniform looks', 'eye20': '20% learned looks'}
    width = 224 * len(panels) + 8 * (len(panels) - 1)
    pipe = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-threads', '1', '-filter_threads', '1',
                             '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x340', '-r', '10', '-i', '-',
                             '-vf', 'scale=iw*2:ih*2:flags=neighbor', '-c:v', 'libx264', '-threads', '1',
                             '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                             str(out)], stdin=subprocess.PIPE)
    remake = Remake(1, 0)
    spacer = np.full((340, 8, 3), (20, 28, 40), np.uint8)
    keys = ('RELEASE', 'UP', 'LEFT', 'DOWN', 'RIGHT')
    try:
        for segment in segments:
            tracks = [load_scene(panel, segment) for panel in panels]
            spec, actions, _ = tracks[0]
            for other, tape, _ in tracks[1:]:
                assert (other['episode'], other['prefix'], other['seed'], tape) == (
                    spec['episode'], spec['prefix'], spec['seed'], actions)
            outputs = [[remake.draw(state) for state in path] for _, _, path in tracks]
            for t in range(len(actions) + 1):
                blocks = []
                for j, ((label, mode), frames) in enumerate(zip(panels, outputs)):
                    if j:
                        blocks.append(spacer)
                    key = 'Real starting frame' if t == 0 else f'Start {segment+1}   Key {keys[int(actions[t-1])]}'
                    blocks.append(compose(frames[min(t, len(frames)-1)], inline_titles[label], labels[mode], key,
                                          t >= len(frames)))
                pipe.stdin.write(np.concatenate(blocks, axis=1).tobytes())
    finally:
        pipe.stdin.close()
        code = pipe.wait()
        remake.close()
    if code:
        raise RuntimeError(f'Video encoder exited with {code}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='step2500-side-by-side')
    parser.add_argument('--panels', nargs='+', default=['step500:uniform', 'step2500:uniform', 'step2500:eye20'])
    parser.add_argument('--segments', nargs='+', type=int, default=[0, 1, 3])
    args = parser.parse_args()
    videos([s.split(':') for s in args.panels], args.segments, RUN / (args.name + '.mp4'))


if __name__ == '__main__':
    main()
