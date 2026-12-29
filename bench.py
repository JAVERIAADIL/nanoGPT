#because parse_args() usually fails inside a notebook cell, because it picks up Jupyter's own arguments
import argparse
import torch
import time
import csv
import os
torch.manual_seed(123)

parser = argparse.ArgumentParser(description = "NanoGPT")
parser.add_argument("--block_size", type = int, default = 128)
parser.add_argument("--batch_size", type = int, default = 8)
parser.add_argument("--dtype", type = str, choices = ["float32", "float16", "bfloat16"], default = "float16")
parser.add_argument("--attn_impl", type = str, choices = ["manual", "sdpa"], default = "sdpa")
parser.add_argument("--steps", type = int, default = 50)

arg = parser.parse_args()

from model import GPTConfig, GPT
model = GPT(GPTConfig( # GPTConfig isn't the model. It only holds the settings, like an order form. GPT builds the actual model from it
                      #GPT(GPTConfig
    n_layer = 6,
    n_head = 6,
    n_embd = 384,
    vocab_size = 65,
    dropout = 0.2,
    bias = False,
    block_size = arg.block_size,
    attn_impl = arg.attn_impl
))
model.to("cuda")

x = torch.randint(0, 65,(arg.batch_size, arg.block_size)). to("cuda")
y = torch.randint(0, 65,(arg.batch_size, arg.block_size)). to("cuda")

ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[arg.dtype] #[]this check argument from dictionary and gets its value
scaler = torch.amp.GradScaler('cuda', enabled=(arg.dtype == 'float16'))
optimizer = model.configure_optimizers(1e-1, 6e-4, (0.9, 0.95), "cuda")
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
def train_setup():
  with ctx:
    logits , loss = model(x,y)
  # print(loss.item()) makes Python wait for the GPU on every step which changes what we measure
  # print(logits.dtype)
  scaler.scale(loss).backward()
  scaler.unscale_(optimizer)

  scaler.step(optimizer)
  scaler.update()
  optimizer.zero_grad(set_to_none=True)
for _ in range(10):
  train_setup()
# print(loss.item())
# print(logits.dtype)
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(50):
  train_setup()
torch.cuda.synchronize()
end = time.perf_counter()
elapsed = end - start
peak_memory = round(torch.cuda.max_memory_allocated()/1024** 2, 1)
print(f"peak memory: {peak_memory:.1f} MB")
print(f"Elapsed time: {elapsed:.6f} seconds")
ms_time_per_step = round(elapsed * 1000 / 50, 1)
s_time_per_step = elapsed / 50
print(f"ms time per step: {ms_time_per_step:.6f} ms")
token_per_sec = round((arg.batch_size * arg.block_size)/(s_time_per_step), 1)
print(f"token/sec: {token_per_sec :.6f} token/sec")
header = ["gpu", "attn_impl", "dtype", "batch_size", "block_size", "ms_per_step", "tokens_per_sec", "peak_mem_mb", "steps"]
data = [[torch.cuda.get_device_name(), arg.attn_impl, arg.dtype, arg.batch_size, arg.block_size, ms_time_per_step, token_per_sec, peak_memory, arg.steps]]
if os.path.exists("results/bench.csv"):
    already_written = True
else:
    already_written = False
with open("results/bench.csv", mode="a", newline="", encoding="utf-8") as file:
  writer = csv.writer(file)
  if not (already_written):
    writer.writerow(header)
  writer.writerows(data) 
