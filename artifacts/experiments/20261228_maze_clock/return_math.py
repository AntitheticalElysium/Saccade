"""Time multiply-add contraction only within the ordered spatial kernel.
A screen of one registered operation, never enabled in the reference.
"""

import sys
from contextlib import contextmanager
from unittest.mock import patch
import work_order as order
from runtime import AS, variants
import address_time

# Include the compiler choice in the cache identity, even when the source is unchanged.
contracted = variants.replacement(
    order.load,
    [
        ('"--fmad=false"', '"--fmad=true"'),
        ("source.encode()", '("contract "+source).encode()'),
    ],
)


class Contract(order.Schedule):
    __getitem__ = variants.replacement(
        order.Schedule.__getitem__, [(" = load()", " = contracted()")], contracted=contracted
    )


@contextmanager
def active(style="global"):
    if style is None:
        yield
        return
    with patch.object(AS, "_recall", Contract(style, fallback=AS._recall)):
        yield


if __name__ == "__main__":
    tests = (
        [("ordered", order.Schedule("global"))]
        + [(str(n), Contract("global", n)) for n in (32, 64, 128, 256)]
        + [("ordered-2", order.Schedule("global"))]
    )
    address_time.run(sys.argv[1], tests)
