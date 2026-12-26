# Monitoring expense

[Plan](PLAN.md). This continuation of the [optimization study](../20261226_query_speed/README.md) targets the cost of checking the parent, separately from learning. It is never imported during training. The GPU entry points require the complete shared world. Use the hardware guard when the training device is free.

```bash
F=artifacts/experiments/20261226_query_speed
X=../20261227_monitor_cost
bash "$F/run.sh" cpu craftax "$X/release.py" cpu 2
bash "$F/run.sh" cpu craftax "$X/monitor.py" cpu 2
bash "$F/run.sh" gpu craftax "$X/monitor.py" cuda
bash "$F/run.sh" gpu craftax "$X/release.py" cuda 10 32
bash "$F/run.sh" gpu craftax "$X/release.py" cuda 10
```

The first CPU monitor test used the number of kernel invocations as an equality check, which explicitly changes with batching. It stopped there. I corrected the check to compare ordered observations after concatenating the groups. It verifies input and noise digests and scores for both alternatives against the ordinary monitor. Both passed, including short cases, unequal lengths and deaths. The maximum overall relative difference was 0.00023%, and each per-window correlation exceeded 0.99999999. Fewer calls are slower on this single CPU. [Full CPU results](monitor_cpu_2.json)

The accelerated eye evaluator leaves the blank answer's residual in place. Tests with fully masked keys and random unused values were exactly equal, including the cases with 2,815 blank rows. Replacing that residual with zero would change the calculation, as the norms in [the test](null_cpu.json) show. The sensory cache is restricted to the evaluator's repeated arms on the same batch.
