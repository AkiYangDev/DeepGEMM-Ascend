"""Compare native MegaGate to SGLang's BF16 router on Ascend 950 and CANN 9.3 P250."""

import os

import torch
import torch.nn.functional as F
import torch_npu

import deep_gemm
from sgl_kernel_npu.operators.moe import moe_gating_top_k


def print_split_plan():
    # Each column cancels a large value just before adding one. A split
    # boundary leaves the one in a different partial sum, where it survives.
    hidden, experts, limit = 5120, 384, 2048
    x = torch.ones(limit, hidden, device='npu', dtype=torch.bfloat16)
    weight = torch.zeros(experts, hidden, dtype=torch.bfloat16)
    for i in range(hidden // 16 - 1):
        end = (i + 1) * 16
        weight[i, 0] = 2.0 ** 40
        weight[i, end - 1] = -(2.0 ** 40)
        weight[i, end] = 1
    weight = weight.npu()
    previous = None
    for rows in range(1, limit + 1):
        logits = F.linear(x[:rows], weight)[0].cpu()
        ends = (logits[:-1].bool() & ~logits[1:].bool()).nonzero().flatten()
        stride = (ends[0].item() + 1) * 16
        splits = 1 if stride == hidden - 16 else (hidden + stride - 1) // stride
        if previous is not None and splits != previous:
            print(f'{{{rows - 1}, {previous}}},', end=' ')
        previous = splits
    print(f'{{{limit}, {previous}}}')


def check_gate():
    torch.manual_seed(3816)
    experts, hidden, k = 384, 5120, 6
    weight = (torch.randn(experts, hidden) / hidden**0.5).bfloat16().npu()
    bias = (torch.randn(experts) * 0.19).npu()
    for rows in (13, 256, 1, 2, 128, 1024, 17, 47, 257, 512, 513, 768, 2048):
        x = (torch.randn(rows, hidden) * 3).bfloat16().npu()
        scores = F.linear(x, weight).float()
        ref_weights, ref_ids, _ = moe_gating_top_k(scores, k, norm_type=2, bias=bias, out_flag=True)
        ids, weights = deep_gemm.bf16_mega_gate(
            x, weight, k, use_shared_as_routed=False, num_shared_experts=0,
            routed_scaling_factor=1.0, ep_rank=0, scoring_func='sqrtsoftplus', bias=bias,
        )
        torch.testing.assert_close(ids, ref_ids.long(), atol=0, rtol=0)
        torch.testing.assert_close(weights, ref_weights, atol=0, rtol=0)
        print(f'{rows:4} rows | {rows * k:5} expert IDs and weights match', flush=True)


if __name__ == '__main__':
    os.environ['DG_MEGA_GATE_CANN_COMPAT'] = '1'
    torch.npu.set_device(0)
    print_split_plan()
    check_gate()
