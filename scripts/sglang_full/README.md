# Full SGLang wheel

The full builder and installation verifier are copied without changes from [sgl-project/sgl-kernel-npu PR 1283, commit 19614cb](https://github.com/sgl-project/sgl-kernel-npu/tree/19614cb2e01f0eed4bb78f1ead7aa442c267e07d/.github/scripts). The accompanying [MIT license](LICENSE) applies to those scripts. The source tree for this wheel descends from [DeepGEMM-Ascend-public PR 65](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/65) at commit a86a44ca72e266bc5b4ad2605da2b48f22d038b8.

Build from a clean checkout with the pinned DeepJIT and magic_enum submodules initialized. The full distribution is named sgl-deepgemm-ascend and exports deep_gemm. The upstream setup.py continues to build the separate deep_gemm_pod distribution.

The compile_grids.py utility checks the two device schedules offline with Bisheng. It compiles and links kernels without launching them.
