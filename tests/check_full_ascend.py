"""Run a small number of serial reference checks against the installed full wheel."""
import argparse
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def check_mhc():
    import test_mega_mhc as mhc

    for rows, layout, mode in [
        (1, "col", "bf16"),
        (17, "row", "bf16fp8"),
        (17, "col", "bf16fp8"),
        (17, "row", "fp4"),
        (17, "col", "fp8fp4"),
        (17, "row", "dual"),
        (65, "col", "dual"),
        (113, "row", "both"),
    ]:
        case = (rows, 5120, layout, mode)
        print("START mhc", *case, flush=True)
        inputs, _ = mhc.make_inputs(rows, 5120, 2026 + rows, device="npu")
        ref = mhc.mhc_reference(**inputs, sf_layout=layout)
        out = mhc.make_outputs(inputs, layout, mode)
        mhc.run_mega_mhc(inputs, out)
        torch.npu.synchronize()
        actual = mhc.logical_outputs(out)
        diffs = mhc.check_correctness(actual, ref, case)
        if mode == "bf16fp8":
            # Pre-FP4 callers use y_gemm_sf / y_routed_sf for their FP8 output.
            old = mhc.make_outputs(inputs, layout, mode)
            suffix = "routed_sf" if layout == "row" else "gemm_sf"
            old["y_" + suffix] = old.pop("y_fp8_" + suffix)
            mhc.run_mega_mhc(inputs, old)
            torch.npu.synchronize()
            old["y_fp8_" + suffix] = old.pop("y_" + suffix)
            mhc.assert_bitwise_equal(mhc.logical_outputs(old), actual, "legacy_fp8")
        print("PASS mhc", *case, "maxdiff", max(diffs), flush=True)


def check_gate():
    import test_mega_gate as gate

    torch.manual_seed(0)
    for m in (1, 16):
        inputs = gate.make_inputs(m, 5120, 384)
        out = gate.make_outputs(inputs)
        ref = gate.run_reference_gemm(inputs)
        gate.run_mega_gate(inputs, out)
        diff = gate.check_correctness(out, ref, inputs)
        print("PASS gate", m, "diff", diff, flush=True)


def check_projection(op):
    import deep_gemm as dg
    sys.path.insert(0, str(Path(__file__).resolve().parent / "experimental"))
    import test_v41_flash as p

    original = p.assert_close

    def compare(x, y):
        print("diff", tuple(x.shape), p.calc_diff(x, y), flush=True)
        original(x, y)

    p.assert_close = compare
    for m, n in ((4, 32768), (17, 36864), (129, 36864)):
        print("START", op, m, flush=True)
        if op == "qkv":
            case = p.make_qkv_case(m, n)
            p.init_qkv_case(case)
            dg.experimental.v41f_qkv_lora(**case)
            torch.npu.synchronize()
            p.check_qkv_reference(case)
        else:
            case = p.make_o_proj_case(m)
            p.init_o_proj_case(case)
            dg.experimental.v41f_wv_o_proj(**case)
            torch.npu.synchronize()
            p.check_o_proj_reference(case)
        print("PASS", op, m, flush=True)
        del case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("mhc", "gate", "qkv", "wv"))
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.npu.current_stream()
    import deep_gemm

    cores = torch.npu.get_device_properties(0).cube_core_num
    print("DEVICE", cores, "wheel", deep_gemm.__version__, deep_gemm.__file__, flush=True)
    assert cores in (28, 32) and deep_gemm.get_num_sms() == cores
    if torch.npu.mem_get_info()[0] < 1536 * 1024**2:
        raise RuntimeError("Less than 1.5 GiB free, skip the test.")
    if args.op == "mhc":
        check_mhc()
    elif args.op == "gate":
        check_gate()
    else:
        check_projection(args.op)
    torch.npu.synchronize()
    print("DONE", args.op, torch.npu.max_memory_allocated() // 2**20, "MiB peak")
