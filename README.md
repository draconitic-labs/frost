# Frost

An engine for language models that are larger than the graphics card, written in Rust. It runs Qwen4 35B A3B, 45 GB of files, on a 16 GB card in a computer with 32 GB of memory, by keeping the weights on disk and fetching the experts each token asks for.

There is one program, `draconitic`. The GPU kernels are inside it, so an NVIDIA driver is all it needs: no Python, no CUDA toolkit. It generates text on the command line, serves the OpenAI chat format on the local machine, and can put part of a model on a second card from AMD.

## Install and run

You need 64-bit Linux and a current [Rust](https://rustup.rs). 1.96 is the version it is tested with. The processor should have AVX2.

```bash
cargo install --locked --git https://github.com/draconitic-labs/frost draconitic
draconitic generate /path/to/model 'The capital of France is' -n 16
```

`/path/to/model` is a GGUF file, the first of several GGUF parts, or a folder with one model in it. The first start reads the files once to check them. Later starts skip that while the files stay unchanged.

Serve a model to any program that speaks the OpenAI format:

```bash
draconitic http /path/to/model --port 8080
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"NAME","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

`GET /v1/models` gives the name to put in `model`. The server answers this computer only and has no password. It refuses requests that a web page from elsewhere sends through your browser. [Consilium](https://github.com/draconitic-labs/consilium) finds it by itself.

| Option | Does |
| --- | --- |
| `--gpu-mib 6144` | Limits the weights kept on the card. Without it the engine uses what's free, less room for the desktop |
| `--device cpu` | Runs without a graphics card |
| `--plan-positions 65536` | Chooses a layout that leaves room for this many tokens |
| `--second-ordinal 1 --split-at 28` | Puts the layers from 28 on a second NVIDIA card |
| `--amd-experts` | Puts whole expert layers on an AMD card, through Vulkan |

`draconitic plan MODEL --positions 65536` prints the layouts it would choose from and what limits each.

## Models

Text only. A model with another shape is refused with the reason.

| Family | How it runs |
| --- | --- |
| Qwen4 35B A3B, Q4_K_M with its lookup table | CUDA, optionally with expert layers on an AMD card. Tools and reasoning levels |
| Qwen3 0.6B to 8B, GGUF or BF16 | CUDA or CPU |
| Qwen3.5 4B, Qwen3.8 27B | CUDA, recurrent state in main memory |
| MiniCPM5 15B, Gemma 4 E4B | CUDA, attention in main memory |
| Muse Glimmer 1.5, Inkling 2 Mini, Mistral 5 Nano and Flash | CUDA, experts fetched as needed |
| SmolLM2 135M, the original folder | CPU or CUDA |

## Measured

### One model, how much memory

Qwen4 35B A3B in Q4_K_M with its Q8_0 table, 45.4 GB. A 15-token prompt, then 48 tokens of Python by a program that has just started, on an RTX 5060 Ti 16 GB, i5-12400 and 32 GB of memory. December 10, 2026. Each row is the middle of two fresh processes in reversed order.

| | First token | Tokens per second | Card memory | Main memory |
| --- | ---: | ---: | ---: | ---: |
| Frost, 6 GiB of weights | 9.7 s | 2.2 | 6.7 GiB | 9.1 GiB |
| llama.cpp, 5 expert blocks on the card | 18.7 s | 1.7 | 5.4 GiB | 9.3 GiB |
| Frost, 10 GiB of weights | 6.4 s | 5.4 | 10.2 GiB | 10.7 GiB |
| llama.cpp, 19 expert blocks on the card | 21.9 s | **5.7** | 12.0 GiB | 14.3 GiB |

llama.cpp was revision `aa16847d`, with its weights mapped on demand by [`llama_compare.cpp`](scripts/llama_compare.cpp) so both parts fit. Every run agreed on all 48 tokens. The computer was in use, and how much of the files was still in memory made the two first-token times of a row differ by 1.5 to 5.8 times. [Every run](results/generated-code.json)

Once the experts a text needs are on the card, a token takes 29 ms in 5.0 GiB. llama.cpp took 34 ms in 5.4 GiB with four processor threads and 25 ms with six. [Four threads](results/paired-capacity-native.json) · [Six](results/paired-capacity-six.json)

### With a BC-160 beside it

The BC-160 is a mining card with 8 GB of fast memory and no display outputs. Qwen4 35B A3B Unbound in the same format, 4,211 new prompt tokens and a 14-token answer, time from start to finish. December 22, 2026. Two runs each way, in the order with, without, without, with.

| | Time | Sent to the RTX |
| --- | ---: | ---: |
| RTX 5060 Ti alone | 83.2, 79.3 s | 23.0, 22.9 GB |
| RTX 5060 Ti and BC-160, 17 expert layers on it | 69.2, 68.8 s | 10.2, 11.0 GB |

[Every run](results/bc160-expert-layers.csv)

### Where it's slower

On the same computer, [Basalt](https://github.com/jesdga95/basalt) answered six short tasks in 28.9 s with Qwen4 35B A3B Unbound in NVFP4, drafting ahead. Frost took 108.0 s with the Q4_K_M version. Asked for three codes in a document of 1,001,587 tokens, Basalt took 6 minutes 13 seconds and Frost 4 hours 17 minutes, or 3 hours 27 minutes with an earlier tune of the model.

### One source for both cards

[`kernels/projection.cu`](kernels/projection.cu) multiplies quantized weights. The same file, compiled by NVIDIA's compiler and by AMD's, gives the same bits on both cards for all 2,048 rows compared.

| Middle of all runs (lowest–highest) | BC-160, 9 runs | RTX 5060 Ti 16 GB, 10 runs |
| --- | ---: | ---: |
| Reading its own memory | 462 (454–463) GB/s | 399 (369–417) GB/s |
| FP32 multiply-adds | 7.4 (6.4–7.4) TFLOP/s | 22.4 (21.7–23.2) TFLOP/s |
| Computer to card | 3.5 (2.4–3.5) GB/s | 24.2 (22.3–25.1) GB/s |
| Card to computer | 3.5 (3.0–3.6) GB/s | 26.2 (24.7–27.7) GB/s |
| Q4_K weights, one vector | 121 (89–121) GB/s | 216 (207–219) GB/s |
| Q4_K weights, eight vectors at once, each counted | 109 (89–110) GB/s | 563 (524–570) GB/s |
| Q8_0 weights, one vector | 130 (108–130) GB/s | 395 (357–399) GB/s |
| Q8_0 weights, eight vectors at once, each counted | 186 (150–186) GB/s | 1,072 (994–1,087) GB/s |

December 30, 2026, 5:13 to 5:31 pm, with [v0.1.0](https://github.com/draconitic-labs/frost/tree/v0.1.0) and 4 GiB of weights. A run's figure is the median of its passes, and no run is left out. [Every run, with clocks, power and temperature](bench/results/2026-12-30-evening)

- **Computer:** i5-12400, 32 GB, Fedora 44, kernel 7.3.11. The processor was busy with other work, at a load of 39 to 52.
- **RTX 5060 Ti:** driver 620.85.02, PCIe 5.0 x8, 180 W limit. The core ran at 2,730 to 2,790 MHz and the memory at 13,801 MHz, at 138 to 172 W and 70 to 75 °C. It was also drawing the desktop, and other programs took 0 to 12% of its time in a typical second of a run, with single seconds up to 95%.
- **BC-160:** HIP 7.1.1, PCIe 3.0 x4, about 1,605 MHz core and 1,000 MHz memory, 92 to 147 W under load, up to 75 °C.
- **While other programs used the cards**, [that afternoon](bench/results): 122 to 182 GB/s for Q4_K with one vector on the RTX, and 19 to 49 GB/s on the BC-160.

Measure your own card. It needs Python, with no packages. One run takes under a minute.

```bash
python3 bench/cards.py nvidia
python3 bench/cards.py amd --arch gfx1011
python3 bench/repeat.py nvidia --runs 10 --out results
```

On Fedora, `sudo dnf install rocm-hip` provides what the AMD side needs. `--arch` is the compiler's name for your chip.

## Tests

```bash
cargo test --release --locked
```

These run on the processor. Tests that need a card or a model are marked ignored and name what they need. The programs in [`scripts`](scripts) check a finished build against real models.

After a change to a `.cu` file, rebuild its driver image with `NVRTC=/path/to/libnvrtc.so.13 python3 scripts/compile_ptx.py projection.cu`. The Vulkan shaders compile with the program.

## Layout

| Folder | What it is |
| --- | --- |
| [`src/engine`](src/engine), [`src/placement`](src/placement) | What fits where, and running it |
| [`src/device`](src/device), [`src/vulkan`](src/vulkan) | NVIDIA and AMD cards |
| [`src/qwen`](src/qwen), [`src/decoder`](src/decoder) | Model families |
| [`src/http`](src/http) | The local server |
| [`kernels`](kernels) | CUDA and WGSL source, with compiled CUDA images |
| [`crates/strata`](crates/strata) | A file format whose first half is a smaller model |
| [`bench`](bench) | The card measurements above |

[Apache License 2.0](LICENSE). [PROVENANCE.md](PROVENANCE.md) lists what came from elsewhere.
