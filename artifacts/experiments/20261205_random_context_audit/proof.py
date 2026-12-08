"""CPU mechanism test. Imports the model without editing its trainer or evaluator."""

import json
from copy import deepcopy
from pathlib import Path

import torch

from saccade import model as M


PATH = Path(__file__).resolve().parent


def once(den, data, code, action, memory, look, episode, valid):
    """Equivalent to ordinary forward with the block's existing KV return retained."""
    x, spatial = den.embed(data, memory, look)
    c = den.conds(code, action)
    window, times = den._window(x.shape[1], episode, valid, x.device)
    bank = []
    for block in den.blocks:
        args = (times.expand(len(x), -1, -1), window) if block.temporal else (spatial, None)
        x, kv = block(x, c, *args, None, den.phys)
        if block.temporal:
            bank.append(kv)
    return den.head(x, c), bank


def maximum(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def compare_record(record, z, first):
    init = record.zero(len(first))
    whole, after = record.scan(z, first, init)
    left, early = record.scan(z[:, :8], first[:, :8], init)
    right, _ = record.scan(z[:, 4:], first[:, 4:], early[:, 3])
    assert torch.equal(whole[:, :8], left)
    assert torch.equal(whole[:, 4:], right)
    assert torch.equal(whole[first], torch.zeros_like(whole[first]))
    return whole, after


def oracle(den, base, current, base_code, current_code, args):
    """One ordinary causal forward for each query, replacing just the final input."""
    results = []
    for t in range(base[0].shape[1]):
        past = lambda b, q: torch.cat((b[:, :t], q[:, t:t + 1]), dim=1)
        memory = tuple(z[:, :t + 1] for z in args[1])
        short = (args[0][:, :t + 1], memory, *(z[:, :t + 1] for z in args[2:]))
        output = den(tuple(past(b, q) for b, q in zip(base, current)),
                     tuple(past(b, q) for b, q in zip(base_code, current_code)), *short)
        results.append(tuple(tensor[:, -1:] for tensor in output))
    return tuple(torch.cat(z, 1) for z in zip(*results))


def main():
    torch.manual_seed(18846)
    torch.set_num_threads(2)
    native = PATH.parent / "20261204_ap1_pacman_v2" / "run" / "world" / "ckpt_05.pt"
    cfg = torch.load(native, map_location="cpu", mmap=True, weights_only=False)["cfg"]
    cfg["denoiser"].update(width=48, heads=3, cond_channels=48, mlp_hidden=96, layers=8,
                           temporal_every=4, temporal_window=4, past_glimpses=True)
    cfg["record"].update(modes=4)
    record = M.Record(cfg)
    a = M.Denoiser(cfg)
    # Fresh initialization would be nearly inert. Make all attention routes nonzero.
    with torch.no_grad():
        for block in a.blocks:
            block.mod.bias.normal_(0, .15)
        for out in a.out:
            out.weight.normal_(0, .08)
        a.record_read[-1].weight.normal_(0, .08)
    b = deepcopy(a)
    bsz, length = 2, 12
    all_shape = ((bsz, length, 81), (bsz, length, 9), (bsz, length))
    clean = tuple(torch.randn(*shape, p.in_features) for shape, p in zip(all_shape, a.inp))
    noise = tuple(torch.randn_like(z) for z in clean)
    shape = (bsz, length)
    first = torch.zeros(shape, dtype=torch.bool)
    first[:, 0] = True
    first[1, 8] = True
    episode = first.cumsum(1)
    valid = torch.ones_like(first)
    valid[0, 0] = False
    boot = torch.ones(bsz, dtype=torch.bool)
    levels = [M.shortcut_levels(shape, a.k_max, boot, torch.device("cpu")) for _ in range(2)]
    tau = tuple(t.float() / a.k_max for t in M._parts(tuple(l[0] for l in levels)))
    inputs = tuple(M._bcast(t, x) * x + (1 - M._bcast(t, x)) * n for x, n, t in zip(clean, noise, tau))
    code = lambda pairs: tuple(M.shortcut_code(t, step, a.k_max) for t, step in pairs)
    student = code(levels)
    reads, _ = compare_record(record, inputs[0], first)
    action = torch.randint(cfg["data"]["actions"], shape)
    belief = torch.randn(bsz, length, a.K, a.W)
    fix = torch.randint(1, 8, (*shape, 2))
    args = action, (belief, reads), fix, episode, valid
    count = [0, 0]
    def call(which):
        def tick(*_):
            count[which] += 1
        return tick
    hooks = [blk.register_forward_hook(call(i)) for i, net in enumerate((a, b)) for blk in net.blocks]
    result, bank = once(a, inputs, student, *args)
    duplicate_bank = b.context_bank(inputs, student, *args)
    duplicate = b.query_context(inputs, student, *args, duplicate_bank)
    for hook in hooks:
        hook.remove()
    assert count == [8, 16]
    for x, y in zip(result, duplicate):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=2e-5)
    assert maximum(result, a(inputs, student, *args)) == 0
    for x, y in zip(bank, duplicate_bank):
        assert maximum(x, y) == 0
    sum(z.square().mean() for z in result).backward()
    sum(z.square().mean() for z in duplicate).backward()
    for p, q in zip(a.parameters(), b.parameters()):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-7, rtol=2e-4)
    with torch.no_grad():
        bank = [tuple(x.detach() for x in kv) for kv in bank]
        half = [(s, e + 1) for s, e in levels]
        half_code = code(half)
        plus = code([(s + a.k_max // 2 ** e, e) for s, e in half])
        teacher1 = a.query_context(inputs, half_code, *args, bank)
        oracle1 = oracle(a, inputs, inputs, student, half_code, args)
        strides = M._parts(tuple(2. ** -e.float() for _, e in half))
        refined = tuple(z + M._bcast(d / (1 - t), z) * (y - z) for z, y, d, t in zip(inputs, teacher1, strides, tau))
        teacher2 = a.query_context(refined, plus, *args, bank)
        oracle2 = oracle(a, inputs, refined, student, plus, args)
        e1 = maximum(teacher1, oracle1)
        e2 = maximum(teacher2, oracle2)
        assert max(e1, e2) < 8e-6
        legacy_delta = maximum(teacher2, a(refined, plus, *args))
        assert legacy_delta > 1e-4
    report = {"student_block_calls": count[0], "separate_bank_and_query_block_calls": count[1],
              "student_max_error": maximum(result, duplicate),
              "gradient_max_error": maximum([p.grad for p in a.parameters() if p.grad is not None],
                                            [q.grad for q in b.parameters() if q.grad is not None]),
              "record_prefix_and_reset_bit_exact": True, "teacher1_causal_reference_max_error": e1,
              "teacher2_causal_reference_max_error": e2, "teacher2_following_legacy_history_max_difference": legacy_delta}
    (PATH / "proof.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
