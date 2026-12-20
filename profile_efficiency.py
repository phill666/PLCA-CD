"""Profile both decoders sequentially on a single CUDA device."""
import argparse
import json

import torch
from thop import profile
from timm.models.pvt_v2 import Attention

from models import PLCACD
from utils.misc import add_model_args, model_options, seed_all


@torch.inference_mode()
def measure(model, inputs, warmup, iterations):
    model.eval()
    executed = {}
    attention_macs = 0

    def count(module, args, output):
        nonlocal attention_macs
        for param in module.parameters(recurse=False):
            executed[id(param)] = param.numel()
        if isinstance(module, Attention):
            tokens, (height, width) = args
            batch, queries, channels = tokens.shape
            keys = queries
            if module.sr is not None:
                sy, sx = module.sr.stride
                keys = (height // sy) * (width // sx)
            # Both attention matrix multiplications, once per executed block and date.
            attention_macs += 2 * batch * queries * keys * channels

    hooks = [layer.register_forward_hook(count) for layer in model.modules()]
    try:
        model(*inputs)
    finally:
        for hook in hooks:
            hook.remove()
    macs, _ = profile(model, inputs=inputs, verbose=False)
    total = macs + attention_macs
    for _ in range(warmup):
        model(*inputs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        model(*inputs)
    end.record()
    torch.cuda.synchronize()
    latency = start.elapsed_time(end) / iterations
    return dict(Params_M=sum(executed.values()) / 1e6, SRA_GMACs=attention_macs / 1e9,
                GMACs=total / 1e9, GFLOPs=2 * total / 1e9, Latency_ms=latency, FPS=1000 / latency)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_args(parser)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.iterations < 1 or args.warmup < 0:
        parser.error("Requires CUDA, positive iterations and nonnegative warmup")
    seed_all(42)
    inputs = tuple(torch.randn(1, 3, 256, 256, device="cuda") for _ in range(2))
    results = dict(gpu=torch.cuda.get_device_name(), precision="FP32", TF32=False,
                   warmup=args.warmup, iterations=args.iterations, batch_size=1, input_size=256)
    options = model_options(args)
    variants = {"M0": {"baseline_m0": True}, "PLCA-CD": options}
    if any(options.values()):
        variants = {"selected": options}
    for name, flags in variants.items():
        net = PLCACD(**flags, pretrained=not args.no_pretrained,
                     pretrained_path=args.pretrained_path).cuda()
        results[name] = measure(net, inputs, args.warmup, args.iterations)
        del net
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
