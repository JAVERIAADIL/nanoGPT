# Day 4: Manual attention vs PyTorch SDPA

**Setup:** Tesla T4, PyTorch 2.14.1, FP16, batch size 8, dropout 0.2, no torch.compile

SDPA here means PyTorch's memory-efficient method. FlashAttention needs a newer GPU (sm80+), and the T4 is sm75.

## Results

| Tokens | Manual MB | SDPA MB | Gap MB | Predicted gap MB | Manual ms | SDPA ms | Speedup |
|---|---|---|---|---|---|---|---|
| 256 | 483 | 351 | 133 | 126 | 21.3 | 17.9 | 1.2x |
| 512 | 1079 | 542 | 537 | 504 | 60.2 | 36.5 | 1.7x |
| 1024 | 3177 | 914 | 2263 | 2016 | 182.5 | 84.1 | 2.2x |

## Why

- **Memory:** manual attention stores the full T x T score matrix, so the gap grows about 4x each time the tokens double. At 1024 tokens, SDPA uses 71% less memory.
- **SDPA memory:** SDPA calculates the same T × T scores as manual attention, but it doesn't store them. So the gap grows 4x when tokens double, while SDPA's own activations only grow 2x.
- **Speed:** both calculate the same scores, but manual also writes the large matrix to GPU memory and reads it back.

## Bug I found: SDPA used more memory than manual

- **Symptom:** at batch 64 and 256 tokens, SDPA used 3160 MB and manual used 2645 MB.
- **Cause:** nanoGPT defaulted to BF16 on the T4, so SDPA silently fell back to the math method, which stores the full matrix.
- **Fix:** `--dtype=float16`. SDPA dropped to 1639 MB.

## Reproduce

```
python train.py config/train_shakespeare_char.py --attn_impl=sdpa --block_size=1024 --batch_size=8 --dtype=float16 --dropout=0.2 --eval_iters=5 --max_iters=100 --compile=False
```
