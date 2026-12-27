"""One serialized scratch pool for the location graphs only.

Every forward clones its outputs. Every derivative recomputes from independent
buffers, clones the complete adjoint, and never reads the forward's scratch.
The surrounding eye keeps its own pool. Reject multistream use explicitly.
"""

import contextlib
from unittest.mock import patch
import torch
from runtime import variants
import replay


@contextlib.contextmanager
def shared():
    private = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream()
    caller = torch.cuda.current_stream()
    if caller != torch.cuda.default_stream():
        raise ValueError("Expected training in the default stream")
    init = variants.replacement(
        replay.Graph.__init__,
        [
            ("        self.net = net", "        pool=private\n        self.net = net"),
            ("        new = torch.cuda.Stream()", "        new = stream"),
        ],
        private=private,
        stream=stream,
    )
    orig = replay.Graph.load

    def check(self, x):
        if caller != torch.cuda.current_stream():
            raise RuntimeError("Camera scratch reuse requires serialized replay")
        orig(self, x)

    with patch.object(replay.Graph, "__init__", init), patch.object(replay.Graph, "load", check):
        yield
