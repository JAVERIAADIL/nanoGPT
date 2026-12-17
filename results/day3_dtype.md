# Day 3: FP32 vs FP16 vs BF16 on a T4

nanoGPT `shakespeare_char`, 500 iters, `--compile=False`, same seed. GPU: Tesla T4.
Iter time read from a normal iteration (not an eval step).

| dtype | iter time (ms) | peak memory (MB) | train loss @500 | val loss @500 | MFU (nanoGPT, vs A100) | Real T4 MFU |
|---|---|---|---|---|---|---|
| float32 | 421.42 | 2671.1 | 1.5280 | 1.7317 | 0.97% | ~37% (of 8.1 TFLOPS) |
| float16 | 129.82 | 1639.4 | 1.5285 | 1.7342 | 3.03% | ~15% (of 65 TFLOPS) |
| bfloat16 | 557.01 | 3160.1 | 1.5234 | 1.7268 | 0.66% | n/a (emulated on T4) |

## Results
- FP16 is **3.25x faster** than FP32 and uses **39% less** peak memory, with the same loss.
- BF16 is **1.32x slower** and uses **18% more** memory than FP32 on a T4.

## Why
1. **Why 39% and not 50%:** FP16 only halves the activations. Weights, gradients and AdamW states stay FP32, and softmax, layernorm and the loss keep FP32 activations for accuracy.
2. **Why BF16 is slower and bigger on a T4:** The T4 (Turing, sm75) has no BF16 tensor cores. Inputs are converted to FP32, computed, and converted back: extra time, and two copies of each tensor at once.
3. **Why FP16 MFU is only ~15%:** Tensor cores shrank the matmul time, so memory-bound ops (attention, GELU, layernorm, optimizer) now dominate. They wait on memory, not math, so the tensor cores sit idle.

## Next
Profile the FP16 and BF16 runs to confirm (expect `aten::mm` well below 69%).
