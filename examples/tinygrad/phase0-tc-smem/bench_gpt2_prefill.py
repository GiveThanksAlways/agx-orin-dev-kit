"""GPT-2 124M prefill benchmark — measures end-to-end latency."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'external', 'tinygrad'))
os.environ.setdefault("HALF", "1")  # FP16

from tinygrad import Tensor, Device, GlobalCounters, dtypes, Variable
from tinygrad.helpers import fetch, Timing
from tinygrad.nn.state import torch_load, load_state_dict, get_state_dict
from examples.gpt2 import Transformer, MODEL_PARAMS

SEQ_LEN = 128
N_WARMUP = 3
N_RUNS = 10

def main():
    print(f"Device: {Device.DEFAULT}")
    print(f"GPT-2 124M, seq_len={SEQ_LEN}, FP16={os.environ.get('HALF','0')}")
    print()

    # Build model
    model = Transformer(**MODEL_PARAMS["gpt2"])

    # Load weights using tinygrad's own loading path
    weights = torch_load(fetch("https://huggingface.co/gpt2/resolve/main/pytorch_model.bin"))
    # Transpose conv1d weights (GPT-2 uses Conv1D which stores [out, in] vs Linear [in, out])
    transposed = ('attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight')
    for k in weights:
        if k.endswith(transposed):
            weights[k] = weights[k].T
    # lm head and wte are tied
    weights['lm_head.weight'] = weights['wte.weight']
    load_state_dict(model, weights)

    if os.environ.get("HALF", "0") == "1":
        from tinygrad.nn.state import get_state_dict
        for v in get_state_dict(model).values():
            v.replace(v.half()).realize()

    # Prefill input
    tokens = Tensor([[50256]*SEQ_LEN])
    start_pos = Variable("start_pos", 0, 1024).bind(0)

    # Warmup
    for i in range(N_WARMUP):
        # Reset KV cache each run
        for layer in model.h:
            if hasattr(layer.attn, 'cache_kv'):
                del layer.attn.cache_kv
        out = model(tokens, start_pos).realize()
        Device[Device.DEFAULT].synchronize()
        print(f"  warmup {i}")

    # Timed runs
    times = []
    for i in range(N_RUNS):
        for layer in model.h:
            if hasattr(layer.attn, 'cache_kv'):
                del layer.attn.cache_kv
        GlobalCounters.reset()
        t0 = time.perf_counter()
        out = model(tokens, start_pos).realize()
        Device[Device.DEFAULT].synchronize()
        t1 = time.perf_counter()
        us = (t1-t0)*1e6
        times.append(us)
        print(f"  run {i}: {us:.0f} us  ({GlobalCounters.kernel_count} kernels)")

    times.sort()
    median = times[len(times)//2]
    best = times[0]
    print(f"\nGPT-2 124M prefill seq={SEQ_LEN} (FP16)")
    print(f"  Median: {median:.0f} us")
    print(f"  Best:   {best:.0f} us")
    print(f"  Kernels: {GlobalCounters.kernel_count}")

if __name__ == "__main__":
    main()
