"""How much fine-versus-blur variation is in the input projection's row space?"""
import json

import torch

from . import retention as R


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    model, _, _ = R.N.E.load("start")
    d, z, entities = R.load("dev", model.belief.spatial_fusion)
    diff = z["fusion"][:, 0] - z["fusion"][:, 1]
    weight = model.belief.percept_in.weight
    dp, dg = z["periphery"].shape[-1], diff.shape[-1]
    fractions, cosines = torch.empty(len(diff)), torch.empty(len(diff))
    ranks = []
    for window in d["win"].unique().tolist():
        mask = d["win"] == window
        cells = d["cells"][mask][0]
        assert torch.equal(d["cells"][mask], cells.expand_as(d["cells"][mask]))
        columns = (81 * dp + cells[:, None] * dg + torch.arange(dg)).flatten()
        matrix = weight[:, columns]
        _, singular, right = torch.linalg.svd(matrix, full_matrices=False)
        rank = int((singular > singular[0] * 1e-6).sum())
        ranks.append(rank)
        delta = diff[mask].flatten(1)
        fractions[mask] = (delta @ right[:rank].T).square().sum(1) / delta.square().sum(1).clamp_min(1e-10)
        obs = z["embed"][mask, 0] - z["embed"][mask, 1]
        cosines[mask] = torch.nn.functional.cosine_similarity(obs, delta @ matrix.T, dim=1)
    mask = d["night"] & entities.any(1) & (diff.flatten(1).norm(dim=1) > 0)
    q = torch.tensor([.1,.5,.9])
    result = dict(per_frame=int(mask.sum()), input_width=9*dg, output_width=len(weight),
                  rank_min=min(ranks),rank_max=max(ranks),
                  rowspace_energy_fraction=fractions[mask].quantile(q).tolist(),
                  mixed_embedding_delta_cosine=cosines[mask].quantile(q).tolist())
    print(json.dumps(result,indent=2))
    (R.OUT/"projection.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    run()
