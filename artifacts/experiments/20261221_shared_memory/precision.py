import prepare as p
from prepare import torch, DEV, I, cache, np

p.setup()
m = I.model("control", DEV)
p.cache = cache / "retest"
p.cache.mkdir(exist_ok=True)
# Use another temporary path to compare inference modes without changing source arrays.
p.cache = cache / "compare"
p.cache.mkdir(exist_ok=True)
p.capture(m, 37)
ref = np.load(cache / "retest/lower37.npy", mmap_mode="r")
a = np.load(p.cache / "lower37.npy", mmap_mode="r")
print((a != ref).mean(), np.abs(a - ref).max(), np.abs(a - ref).mean(dtype=float))
