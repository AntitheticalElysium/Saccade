"""Apply only the measured AP1 fast path in a dedicated experiment process."""
from importlib import import_module

from . import pointwise

FLAGS = ("point", "attn", "eye", "rot", "emod")


def install():
    """Call once before constructing the world's predictive eye or taking a step."""
    package = "artifacts.experiments.20261208_ap1_speed_"
    for name in ("eye.fast", "eye.rotary", "eye.modulate"):
        import_module(package + name).install()
    attention = import_module(package + "attention.fast")
    attention.install(strict=True)
    pointwise.install(True, spatial=attention.spatial, swiglu=True)
