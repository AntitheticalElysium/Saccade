"""The eight sequences now come from a behavior model without fixed action identities or control templates."""

from .core import OLD, np, torch, sys, log, write, save, RUN, restore, read, measure
from .dataset import dataset, branch
from . import sweep, motor
from .grades import metrics
from .offers import collect

NAMES = ["sight:forecast_detach", "store:forecast_detach", "new:forecast_detach", "store"]


@torch.no_grad()
def proposals(role, tag):
    if (RUN / (role + tag + "_plans.npz")).exists():
        return
    z = dataset(role)
    obs = {k: z[k] for k in ("b", "v", "g", "p", "fix", "past", "rec", "t")}
    net = motor.rebuild("sight", sweep.SEEDS[0], "cpu")
    table = OLD.data(role + "_panel")["rows"]
    ii = np.where((table[:, 2] == 0) | (role == "train"))[0]
    h = 5 if tag == "p" else 7
    rng = torch.Generator().manual_seed({"train": 170109, "valid": 171301, "dev": 170711}[role] + h * 50000)
    tape = []
    for j in torch.tensor(ii).split(256):
        logits = net(obs, j)[0][:, :h]
        # Independent categorical draws. Keep ties and repeats, no filtering.
        g = -torch.empty((len(j), 8, h, 17)).exponential_(1.0, generator=rng).log()
        tape.append((logits[:, None] + g).argmax(3).numpy())
    plans = np.concatenate(tape)
    save(role + tag + "_plans", plans=plans, index=ii, rows=table[ii])
    log(role, tag, plans.shape, np.bincount(plans.flatten()))


def test(dev):
    sweep.select("p", NAMES)
    sweep.evaluate("p", NAMES, dev, ["p", "q"])


def results():
    sections = {}
    sel = read("selection_p")["winner"]
    for tag in ["p", "q"]:
        z = {k: v.numpy() for k, v in branch("dev", tag).items()}
        e = z["rows"][:, 0]
        plans = z["plans"]
        pay = z["total"]
        out = dict(
            n=len(e),
            oracle=measure(e, pay.max(1), y=pay.mean(1)),
            counts=np.bincount(plans.flatten(), minlength=17),
            variety=np.mean([len(np.unique(v, axis=0)) for v in plans]),
            unique=len(np.unique(plans.reshape(-1, plans.shape[-1]), axis=0)),
        )
        zz = {k: restore(f"pred_p_{tag}_{k}") for k in NAMES}
        allm = {k: metrics(v["full"], z) for k, v in zz.items()}
        ref = allm[NAMES[0]]
        for key, vals in allm.items():
            d = {k: measure(e, v.mean(0), y=ref[k].mean(0)) for k, v in vals.items()}
            d["seeds"] = vals["value"].mean(1)
            d["vactor"] = measure(e, vals["value"].mean(0), y=pay.mean(1))
            d["vmodal"] = measure(e, vals["value"].mean(0), y=allm["store"]["value"].mean(0))
            d["interventions"] = {}
            for cond in ("empty", "hidden", "wrong", "swap", "screen", "blank"):
                if cond not in zz[key]:
                    continue
                d["interventions"][cond] = measure(
                    e, vals["value"].mean(0), y=metrics(zz[key][cond], z)["value"].mean(0)
                )

            # common completions preserving the chosen first action.
            def extension(s):
                first = plans[np.arange(len(e)), s.argmax(-1), 0]
                compatible = plans[None, :, :, 0] == first[..., None]
                other = np.where(compatible, zz[NAMES[0]]["full"], -np.inf).argmax(-1)
                return pay[np.arange(len(e)), other].mean(0)

            d["first"] = measure(e, extension(zz[key]["full"]), y=ref["value"].mean(0))
            out[key] = d
            log(tag, key, d["value"], d["first"])
        sections[tag] = out
    write("free", dict(calibrated=sel, results=sections))


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "collect":
        for role in sys.argv[2:]:
            proposals(role[:-1], role[-1])
            collect(role[:-1], 5 if role[-1] == "p" else 7, role[-1])
    if task in ("fit", "test"):
        torch.cuda.set_per_process_memory_fraction(0.22)
    if task == "fit":
        sweep.run("p", NAMES, "cuda")
    if task == "test":
        test("cuda")
        results()
    if task == "report":
        results()
