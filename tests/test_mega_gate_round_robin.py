"""Check MegaGate's forced round-robin routing and graph-owned output buffers."""

import torch

import deep_gemm


def expected(rows, experts, topk, ep_size, offset, scale, live, mapping, counts, ep_rank):
    token = torch.arange(rows, dtype=torch.int64)
    deal = token[:, None] * topk + torch.arange(topk) + offset
    per_rank = experts // ep_size
    ids = (deal % ep_size) * per_rank + (deal // ep_size) % per_rank
    if mapping is not None:
        replicas = (ep_rank + token[:, None] * 23333) % counts[ids]
        ids = mapping[ids, replicas].to(torch.int64)
    valid = token[:, None] < live
    weights = torch.full((rows, topk), scale / topk, dtype=torch.float32)
    return ids.masked_fill(~valid, -1), weights.masked_fill(~valid, 0)


def check(rows, ep_size, count_dtype, with_map, experts=384, rank=3):
    topk, hidden = 6, 512
    offset, scale = 1037, 1.75
    x = torch.randn((rows, hidden), device="npu", dtype=torch.bfloat16)
    w = torch.randn((experts, hidden), device="npu", dtype=torch.bfloat16)
    live = torch.tensor([rows], device="npu", dtype=count_dtype)
    ids = torch.empty((rows, topk), device="npu", dtype=torch.int64)
    weights = torch.empty((rows, topk), device="npu", dtype=torch.float32)
    table_cpu = counts_cpu = None
    if with_map:
        logical = torch.arange(experts, dtype=torch.int32)
        counts_cpu = torch.where(logical % 3 == 0, 2, 1).to(torch.int32)
        table_cpu = torch.stack((logical, logical + experts), dim=1)

    def gate():
        got_weights, got_ids = deep_gemm.bf16_mega_gate(
            x, w, topk, routed_scaling_factor=7.0, ep_rank=rank,
            to_physical_map=table, logical_count=counts, out=(ids, weights),
            round_robin=True, ep_size=ep_size, deal_offset=offset,
            override_weight_scale=scale, num_token_non_padded=live,
        )
        assert got_ids.data_ptr() == ids.data_ptr()
        assert got_weights.data_ptr() == weights.data_ptr()

    table = table_cpu.npu() if with_map else None
    counts = counts_cpu.npu() if with_map else None
    gate()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        gate()
    for n in (rows, max(rows - 3, 0), 0, rows):
        live.fill_(n)
        graph.replay()
        expected_ids, expected_weights = expected(
            rows, experts, topk, ep_size, offset, scale, n, table_cpu, counts_cpu, rank,
        )
        actual_ids = ids.cpu()
        torch.testing.assert_close(expected_ids, actual_ids, rtol=0, atol=0)
        torch.testing.assert_close(expected_weights, weights.cpu(), rtol=0, atol=0)
        expected_counts = torch.bincount(
            expected_ids[expected_ids >= 0] // (experts // ep_size), minlength=2 * ep_size
        )
        actual_counts = torch.bincount(
            actual_ids[actual_ids >= 0] // (experts // ep_size), minlength=2 * ep_size
        )
        assert torch.equal(expected_counts, actual_counts)
    print("ROUND_ROBIN_PASS", rows, ep_size, count_dtype, with_map, flush=True)


if __name__ == "__main__":
    import torch_npu

    torch.manual_seed(71)
    torch.npu.set_device(0)
    for case in ((1, 8, torch.int32, False), (17, 8, torch.int32, True),
                 (128, 32, torch.int64, True), (256, 8, torch.int64, False),
                 (32, 64, torch.int32, False, 384, 63),
                 (24, 64, torch.int64, True, 128, 63),
                 (1024, 64, torch.int32, True, 384, 63)):
        check(*case)
    x = torch.empty((0, 512), dtype=torch.bfloat16, device="npu")
    w = torch.empty((384, 512), dtype=torch.bfloat16, device="npu")
    out = deep_gemm.bf16_mega_gate(
        x, w, 6, routed_scaling_factor=1., ep_rank=0, round_robin=True, ep_size=8
    )
    assert all(y.shape == (0, 6) for y in out)
    print("EMPTY_RANK_PASS", flush=True)
