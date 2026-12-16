"""Identity in place of the predicted shift. No new fits. The same second set of real starts."""

from .core import np, measure, log, save, write
from .factorial import table, stats


def audit():
    rep = table("replica")
    sub = table("intervene")
    e = rep["ep"]
    np.testing.assert_array_equal(e, sub["ep"])
    out = {}
    rows = {}
    effects = []
    for role, control in [("reference", "matched"), ("guided", "memory")]:
        a = stats(rep, 64, role)
        b = stats(sub, 64, role)
        c = stats(rep, 64, control)
        effects.append(a["total"] - b["total"])
        out[role] = {k: measure(e, v, y=b[k]) for k, v in a.items()}
        out[role]["training"] = measure(e, b["total"], y=c["total"])
        out[role]["first_action"] = measure(e, rep[role + "_act"][:, 0] != sub[role + "_act"][:, 0])
        out[role]["first_tv"] = measure(
            e,
            0.5
            * abs(rep[role + "_prob"][:, 0].astype(float) - sub[role + "_prob"][:, 0].astype(float)).sum(1),
        )
        diff = rep[role + "_act"] != sub[role + "_act"]
        died = rep[role + "_death"]
        same = ((np.cumsum(diff, axis=1) - diff) == 0) & ((died.cumsum(axis=1) - died) == 0)
        vary = 0.5 * abs(rep[role + "_prob"].astype(float) - sub[role + "_prob"].astype(float)).sum(2)
        out[role]["before_divergence"] = measure(e, vary, same)
        out[role]["ever"] = measure(e, (diff & same).any(1))
        out[role]["by16"] = measure(e, (diff & same)[:, :16].any(1))
        np.testing.assert_array_equal(rep[role + "_fix"][same], sub[role + "_fix"][same])
        np.testing.assert_array_equal(
            rep[role + "_reward"][same & ~diff], sub[role + "_reward"][same & ~diff]
        )
        np.testing.assert_array_equal(rep[role + "_fix"][:, 0], sub[role + "_fix"][:, 0])
        rows[role + "_on"] = a["total"]
        rows[role + "_off"] = b["total"]
        rows[role + "_other"] = c["total"]
        log(role, out[role]["total"], out[role]["training"])
    out["pooled"] = measure(e, np.mean(effects, axis=0))
    out["trained_without"] = measure(
        e,
        (rows["reference_off"] + rows["guided_off"]) / 2,
        y=(rows["reference_other"] + rows["guided_other"]) / 2,
    )
    save("use", ep=e, **rows)
    write("use", out)
    log(out["pooled"], out["trained_without"])


if __name__ == "__main__":
    audit()
