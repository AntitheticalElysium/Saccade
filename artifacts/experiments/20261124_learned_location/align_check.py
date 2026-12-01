import importlib, os, sys, json, numpy as np, torch
L = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
parts = L.load(L.RUN / "location_v9b.pt")
panel = torch.load(L.LM.DATA / "tokens_panel.pt")[:int(sys.argv[1])]
masks = []
for r in panel:
    m = np.zeros(r["T"] + 1, bool)
    for a, Lr, s_ in L.return_events(r)[0]:
        m[a:a + Lr] = True
    masks.append(m)
res = L.read_reach(parts, panel, masks, drifted_only=True, budgets={"all_cues": BT.BUDGET, "view_only": (0, 24, 0)})
print(os.environ.get("ALIGN_VIEWS", "1"), json.dumps(res))
