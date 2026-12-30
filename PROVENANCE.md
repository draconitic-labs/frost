# What came from elsewhere

| Part | Source | License |
| --- | --- | --- |
| `kernels/iq3s.in`, the IQ3_S magnitude table | ggml's `iq3s_grid` in [`ggml-common.h`](https://github.com/ggml-org/llama.cpp/blob/5f85959287ca8e7e9bdeff2b03508be33e384010/ggml/src/ggml-common.h). All 512 values are the same. Copied from [splash](https://github.com/incoai/splash/blob/main/runtime/metal/abi/QuantTables.h), which takes it from there too | MIT |
| The GGUF block layouts in `src/weights.rs` and `kernels/projection.cu` | [ggml](https://github.com/ggml-org/llama.cpp) | MIT |
| The Qwen4 chat format in `src/qwen/tokenizer/chat.rs` | Written after Qwen's [`encoding_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py) | Apache 2.0 |
| The Philox random numbers in `src/greedy/perturbed.rs` | Written after Salmon et al., *Parallel random numbers: as easy as 1, 2, 3* | |
| `crates/strata` | Draconitic Labs | MIT or Apache 2.0 |

`scripts/llama_compare.cpp` links against llama.cpp when you build it for a comparison. The engine doesn't contain it.

Rust dependencies are named in `Cargo.toml` and keep their own licenses. Models aren't included and have theirs.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
