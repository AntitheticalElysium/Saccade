"""Compute the same variable-length chunk layout once per belief call, including resets.
One integer index per stream replaces an implicit dynamic mask at each use.
"""

import inspect
from runtime import torch, variants, MIXER, BELIEF, M


def layout(seg):
    if seg is None:
        return None
    b, lens = seg.shape
    start = torch.ones_like(seg, dtype=torch.bool)
    start[:, 1:] = seg[:, 1:] != seg[:, :-1]
    counts = start.sum(1)
    stream, where = start.nonzero(as_tuple=True)
    begin = stream * lens + where
    cu = torch.cat([begin, begin.new_full((1,), b * lens)]).int()
    last = counts.cumsum(0) - 1
    carry = seg[stream, where] == 0
    return stream, cu, carry, last


def apply(use, batch=False, little=False):
    src = inspect.getsource(MIXER)
    i = src.index("            seg = torch.zeros(Bn, L")
    j = src.index("        flat = lambda", i)
    dispatch = """            if isinstance(seq_idx,tuple):
                stream,cu,cont,last=seq_idx
            else:
                stream,cu,cont,last=layout(seq_idx if seq_idx is not None else torch.zeros(Bn,L,device=inputs.device,dtype=torch.long))
            def pick(s):
                return torch.where(cont.view(-1,*([1]*(s.ndim-1))),s[stream],0.)
            states=tuple(pick(s) for s in (carry.angle,carry.ssm,carry.k,carry.v))
"""
    edits = [(src[i:j], dispatch)]
    # Preserve the same carried-angle correction as the long-block adapter.
    if "y, angle, ssm, k, v = mamba3_siso_combined(" in src:
        edits += [
            (
                "y, angle, ssm, k, v = mamba3_siso_combined(",
                "y, kernel_angle, ssm, k, v = mamba3_siso_combined(",
            ),
            (
                "        return c.out_proj(y.to(x.dtype)), Mamba3Carry(",
                """        if torch.is_grad_enabled() and kernel_angle.requires_grad:
            endpoint=kernel_angle.float()
            angle=angle+(endpoint-endpoint.detach())
        return c.out_proj(y.to(x.dtype)), Mamba3Carry(""",
            ),
        ]
    if batch:
        edits.append(
            (
                "        y, kernel_angle, ssm, k, v = mamba3_siso_combined(",
                """        if last is None or isinstance(last,slice) or len(stream)==Bn:
            cu=None
            flat=lambda v:v
            heads=lambda v:v.transpose(1,2)
        y, kernel_angle, ssm, k, v = mamba3_siso_combined(""",
            )
        )
    if little:
        old = "chunk_size=c.chunk_size, Input_States=states,"
        edits.append(
            (
                old,
                "chunk_size=(16 if L==2 and backend=='contiguous' and not torch.is_grad_enabled() else c.chunk_size), Input_States=states,",
            )
        )
    fast = variants.replacement(MIXER, edits, layout=layout)
    line = "        for i, (norm, mixer, c) in enumerate(zip(self.norms, self.mixers, carry)):"
    top = variants.replacement(BELIEF, [(line, "        seq_idx=layout(seq_idx)\n" + line)], layout=layout)
    use(M.FunctionalMamba3, "forward", fast)
    use(M.Belief, "forward", top)
