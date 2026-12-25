"""The mode can change just because the location changes. Measure detail separately."""

from compare import get, np, ordinary, demo, top, q, act, write, grouped, expert, actual, ep, ROOT

fake = get("blur_chosen")


def cond(a, b):
    return (a * b).sum(1)


def location(x):
    freqs = np.eye(17)[x.astype(int)].mean(1)
    return np.ptp(x, axis=1) > 0, 1 - (freqs * freqs).sum(1)


rows = np.arange(len(ep))[:, None]
sharp, pair = location(top)
blurred, bpair = location(fake)
p = cond(q, top != fake)
d = dict(
    choices_diverge=sharp,
    blur_diverge=blurred,
    both=sharp & blurred,
    sharp_only=sharp & ~blurred,
    blur_only=blurred & ~sharp,
    two_uniform_sharp=pair,
    two_uniform_blurred=bpair,
    same_location_sharp_blur=p,
    any_detail=(top != fake).any(1),
    same_location_uniform=(top != fake).mean(1),
    match_gain_detail=cond(q, (top == act[:, None]).astype(float) - (fake == act[:, None])),
    payoff_detail=cond(q, actual[rows, top.astype(int)] - actual[rows, fake.astype(int)]),
    payoff_choice=cond(q - 1 / 49, actual[rows, top.astype(int)]),
)
res = {}
for tag, mask in [("ordinary", ordinary), ("demo", ordinary & demo), ("other", ordinary & ~demo)]:
    res[tag] = dict(
        n=int(mask.sum()), **dict(zip(d, grouped(mask, np.column_stack(list(d.values()))).tolist()))
    )
write("acuity", res)
np.savez_compressed(ROOT / "acuity.npz", episode=ep, expert=expert, ordinary=ordinary, **d)
print(res["ordinary"])
