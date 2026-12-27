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

## When the belief asks three times

The newer maze proposal uses our same batched memory product with a separate slice of a wider value on each of three rounds. [This CPU test](three.py) exercises each address and value gradient against the literal product, keeping the same 64-step refresh for long blocks. It uses the proposed package and its synthetic stress inputs, with no training, no changed files there and no GPU involvement. [Results](rounds_cpu.json)

With 257 valid prior records and two streams, all three rounds had nonzero address and value gradients. Outputs matched exactly at 64 and 256 steps. The largest relative difference among the six per-round address and value gradients was 0.000000205. This is a CPU result for the matrix product. It does not certify the fused GPU package, the runtime, the quality of the actual learned reads or the benefit of a third round.

There is a blind spot in an aggregate gradient check. At 64 steps from an empty past, the norms for the full three question modules were 0.441, 0.326 and 0.245. The gradients to all actual address parameters and all earlier values were **zero**. Each module's normalization also processes the present state, and this alone can make its total gradient positive. Include at least one warm history and count the query parameters excluding that normalization and the value slice separately in a GPU check. The 256-step empty-start check does exercise retrieval after fresh writes become available.
