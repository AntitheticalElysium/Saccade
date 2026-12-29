"""Time the complete late private update AFTER warm-up, boundary by boundary.
Nested times overlap. Do not use profiling overhead for the headline rate.
"""

from common import TR, B, MODE, torch, install, patch, save
import retention as engine
import timing as t
import sys
from collections import defaultdict


class Sample:
    def __init__(self, warm):
        self.index = 0
        self.records = []
        self.warm = warm
        self.tag = t.Clock
        self.tag.record = False

    def begin(self):
        self.index += 1
        self.tag.record = self.index > self.warm
        self.tag.stack = []
        self.tag.events = []
        self.tag.segment("data")

    def mark(self, stage):
        self.tag.segment(stage)

    def end(self):
        if not self.tag.record:
            return
        self.tag.segment(None)
        assert not self.tag.stack
        torch.cuda.synchronize()
        values = defaultdict(float)
        for key, a, b in self.tag.events:
            values[key] += a.elapsed_time(b) / 1000.0
        self.tag.record = False
        self.records.append(dict(values))


def main(length, n, warm):
    sample = Sample(warm)
    generate = engine.replacement

    def augment(fn, edits, **env):
        assert fn is TR.p1
        edits = edits.copy() + [
            ("        chunk = streams.next(S)", "        sample.begin()\n        chunk = streams.next(S)"),
            ('        st["update"] += 1', '        st["update"] += 1\n        sample.end()'),
        ]
        for line, word in [
            ('        fields.join(st["frames"])', "acquisition"),
            ("        at_checkpoint =", "setup"),
            ("            terms, carry_new", "world_forward"),
            ("            loss.backward()", "world_backward"),
            ("            M.carry_put(carry", "commit"),
            ("        first_gradient(model,st)", "norm"),
            ("        controller.learn(observed)", "teaching"),
            ("        opt.step()", "step"),
        ]:
            # first_gradient only exists after applying the earlier edits.
            idx = len(line) - len(line.lstrip())
            edits.append((line, line[:idx] + f"sample.mark('{word}')\n" + line))
        return generate(fn, edits, **env, sample=sample)

    B.provenance()
    if n == warm == 0:
        with install(MODE), t.hooks(True), patch.object(engine, "replacement", augment):
            assert callable(engine.resumed(length, n, compile_only=True))
        assert not torch.cuda.is_initialized()
        print("Instrumentation compiled and imported on CPU.")
        return
    torch.cuda.set_per_process_memory_fraction(0.865)
    with install(MODE), t.hooks(True), patch.object(engine, "replacement", augment):
        logs, eye, grads = engine.resumed(length, n)
    assert len(sample.records) == n - warm
    tab = t.summed(sample.records)
    top = {k: v for k, v in tab.items() if "/" not in k}
    report = dict(
        mean=tab,
        top=top,
        clock=sample.records,
        elapsed=[r["sec_per_update"] for r in logs],
        peak=torch.cuda.max_memory_allocated() / 2**30,
    )
    print(length, top, flush=True)
    save(f"time_{length}", report)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
