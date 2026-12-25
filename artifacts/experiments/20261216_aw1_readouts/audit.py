"""Adversarial audit of the pre-command motor boundary and the post-command displacement query."""

from .common import C, log, np, torch, measure, dump, save
from .fit import rebuild
from .evaluate import cls, rawcode
from .dataset import read
from craftax.craftax_classic.constants import SOLID_BLOCKS, BlockType
import sys


def predict(net, d, move):
    outs = []
    for idx in torch.arange(len(move)).split(256):
        outs.append(net(net.inputs(d, idx), move[idx]))
    return torch.cat(outs)


@torch.no_grad()
def run(name, seed):
    net = rebuild("motion", name, seed)
    code = rawcode()
    dev = read("dev")
    n = len(dev["b"])
    e = dev["episode"].numpy().reshape(-1, 128)[:, 0]
    d = C.Data()
    clock = d.starts[e, None] + np.arange(128)
    pose = d.l["s_pos"][clock].astype(int)
    assert (pose[:, :, None] - pose[:, 0, None, None] == dev["pos"].numpy().reshape(-1, 128, 1, 2)).all()
    hit = []

    # For offline auditing only, physical constraints implied by the simulator's pre-action state.
    # Validate the rule on the recorded steps and, separately, every real fork.
    def rule(ix):
        pos = d.l["s_pos"][ix].astype(int)
        delta = np.array(list(C.G.MOVE.values()))
        loc = pos[:, None] + delta
        labels = d.l["s_view"][ix].reshape(len(ix), -1)[:, [30, 32, 22, 40]]
        asleep = d.l["s_sleep"][ix].astype(bool)
        occ = np.zeros((len(ix), 4), bool)
        for k in C.G.KINDS[:3]:
            p = d.l["s_" + k + "_p"][ix].astype(int)
            occ |= (((loc[:, :, None] == p[:, None]).all(-1)) & d.l["s_" + k + "_m"][ix, None]).any(-1)
        solid = np.isin(labels, np.r_[np.asarray(SOLID_BLOCKS), BlockType.OUT_OF_BOUNDS.value])
        no = solid | occ | asleep[:, None]
        return delta[None] * ~no[..., None], occ, solid, asleep

    idx = clock.reshape(-1)
    target, occupancy, obstacle, sleep = rule(idx)
    a = dev["target"]
    active = (a > 0) & (a <= 4)
    source = np.where(active)[0]
    np.testing.assert_array_equal(target[source, a[active].numpy() - 1], dev["movement"][active].numpy())
    engine = np.load(C.OUT / "engine.npz")
    epi, t = engine["choices"][:, :2].astype(int).T
    np.testing.assert_array_equal(rule(d.starts[epi] + t)[0], engine["delta"][:, 1:5])
    real = cls(target, code)
    out = {}
    for key, input_data in [
        ("original", dev),
        ("prior", {**dev, "world": dev["empty"]}),
        ("wrong", {**dev, "world": dev["foreign"]}),
        ("shuffle", {**dev, "world": dev["world"].roll(128, 0)}),
    ]:
        z = torch.stack([predict(net, input_data, torch.full_like(a, i)) for i in range(1, 5)], 1)
        logits = z.numpy()
        prob = z.softmax(-1).numpy()
        correct = logits.argmax(-1) == real
        rows = np.repeat(e, 128)
        chosen = a.numpy()[:, None] == np.arange(1, 5)
        valid = ~chosen
        part = {}
        for k, mask in [
            ("all", np.ones_like(real, bool)),
            ("alternative", valid),
            ("given", chosen),
            ("mobs", occupancy & ~sleep[:, None]),
            ("terrain", obstacle & ~sleep[:, None] & ~occupancy),
            ("open", target.any(-1)),
            ("sleep", np.broadcast_to(sleep[:, None], valid.shape)),
            ("night", np.broadcast_to(d.l["s_light"][idx, None] < 0.5, valid.shape)),
            ("first", np.broadcast_to((np.arange(n) % 128 == 0)[:, None], valid.shape)),
        ]:
            part[k] = measure(rows, correct, mask)
        part["all_four"] = measure(rows, correct.all(1))
        part["expectation"] = measure(rows, np.take_along_axis(prob, real[..., None], -1)[..., 0])
        out[key] = part
        hit.append(correct)
        log(key, [(k, v["n"], round(v["mean"], 6)) for k, v in part.items() if v])
    errors = np.column_stack(np.where(~hit[0]))
    save(f"audit_{name}_{seed}", hits=np.stack(hit), ep=e, action=a.numpy(), labels=real, errors=errors)
    dump(f"audit_{name}_{seed}", out)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
