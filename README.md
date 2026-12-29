<p align="center">
  <a href="https://owlore.xyz"><img src="brand/owlore-x-banner.png" alt="Owlore. Teach it once. It remembers. Four pixel owls on a branch at dusk." width="100%"></a>
</p>

<p align="center">
  <b>Train and run language models on the computer you already own.</b><br>
  One engine in Rust, from a browser tab to your GPU. No Python, no cloud, no account.
</p>

<p align="center">
  <a href="https://github.com/OwloreAI/owlore/actions/workflows/ci.yml"><img src="https://github.com/OwloreAI/owlore/actions/workflows/ci.yml/badge.svg?event=push" alt="Tests on Linux, Windows and in the browser build"></a>
  <a href="https://github.com/OwloreAI/owlore/actions/workflows/download.yml"><img src="https://github.com/OwloreAI/owlore/actions/workflows/download.yml/badge.svg" alt="The Windows download, opened and trained in"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1f8f80" alt="MIT license"></a>
  <a href="https://owlore.xyz"><img src="https://img.shields.io/badge/site-owlore.xyz-f0a020" alt="owlore.xyz"></a>
  <a href="https://x.com/OwloreAI"><img src="https://img.shields.io/badge/X-@OwloreAI-0a1d08" alt="@OwloreAI on X"></a>
</p>

<p align="center">
  <a href="https://owlore.xyz/try">Try it in your browser</a> ·
  <a href="https://owlore.xyz/download">Download for Windows</a> ·
  <a href="https://owlore.xyz/learn">Learn how it works</a> ·
  <a href="docs/reference.md">Reference</a>
</p>

## Correct it once

A model gets something wrong. You write the answer it should have given, press **Teach**, and it trains on your own machine until it knows.
Before each lesson it reads 24 everyday conversations and keeps repeating its own choices from them, so the new answer does not push out the rest.

<table>
  <tr>
    <td width="50%"><img src="site/img/app-model.webp" alt="The app: choosing a model"><br><b>Pick a model.</b> Llama, Mistral, Qwen2, Qwen3, Gemma 3 or SmolLM2 from Hugging Face.</td>
    <td width="50%"><img src="site/img/app-teach.webp" alt="The app: training on your own text"><br><b>Teach it.</b> Your notes, chats or posts. A tenth is kept aside to measure progress.</td>
  </tr>
  <tr>
    <td><img src="site/img/app-export.webp" alt="The app: exporting the model"><br><b>Take it anywhere.</b> GGUF for Ollama and LM Studio, a PEFT adapter, or the full model.</td>
    <td><img src="site/img/app-token.webp" alt="The app: checking a made-up token on Ink"><br><b>Check a token.</b> Who holds it on Ink, read from the chain and held against your own rules.</td>
  </tr>
</table>

## Start

The quickest way is [in your browser](https://owlore.xyz/try): nothing to install, and nothing you type leaves the page.
For the app or the terminal program on Windows, take the zip from the [download page](https://owlore.xyz/download).

To build the terminal program yourself, with [Rust](https://rustup.rs) installed:

```sh
git clone https://github.com/OwloreAI/owlore && cd owlore
cargo build --release -p owlore-cli        # makes target/release/owlore
```

Then, from a model on Hugging Face to a file for Ollama:

```sh
owlore pull  Qwen/Qwen2.5-0.5B-Instruct
owlore train Qwen/Qwen2.5-0.5B-Instruct notes.txt --out mine/
owlore chat  Qwen/Qwen2.5-0.5B-Instruct --adapter mine/
owlore export Qwen/Qwen2.5-0.5B-Instruct --adapter mine/ --gguf mine.gguf --weights q8
```

`owlore` alone opens the terminal interface, and `owlore pc` says how large a model your computer can train.

## What is inside

| | |
|---|---|
| **Training** | LoRA or full, on the CPU; LoRA on the GPU through wgpu, with the base model in 16, 8 or 4 bits |
| **Running** | Chat, an OpenAI-style server, and an agent with tools and a memory |
| **Browser** | The same engine in WebAssembly: it trains and writes inside a tab |
| **Tokens on Ink** | Holders, linked wallets, launch buys and liquidity. It only reads: no private key, no transaction |
| **3D** | A small scene language and its renderer. The owl below is text, rendered by Owlore |

<p align="center"><img src="site/img/3d-nali.webp" alt="Nali the owl built from small green cubes, rendered by the 3D studio" width="560"></p>

## Is it right?

The engine is compared with the tools people already trust, and the commands to repeat it are in the [reference](docs/reference.md#checks-last-run-on-december-28-2026-gpu-vs-cpu-export-chat-template-and-inference-on-december-27-windows-10-74-gb-ram-integrated-radeon).

- **Against Transformers:** the same tokens and the same greedy text, on three real models.
- **Against PyTorch and PEFT:** gradients agree within 2.5e-6, and adapters load in PEFT with the same loss.
- **Against llama.cpp:** exported Q8_0 and Q4_0 weights are identical byte for byte.
- **The Windows download itself:** a [script](tests/download_check.mjs) takes the zip from owlore.xyz, compares its SHA-256, opens the app,
  trains the built-in model, exports it and opens the result again. [See its runs](https://github.com/OwloreAI/owlore/actions/workflows/download.yml), with pictures.
- **On every push:** Linux, Windows and the browser build. The Mac test is started by hand, because GitHub rarely has a Mac free for this
  repository: it last passed on December 28, 2026, and later changes have not run on a Mac yet.

What does not work yet is written down too: see [known limits](docs/reference.md#known-limits). The main ones: ready-made downloads are for
Windows only, and training on the GPU is LoRA only.

## Find your way

| Folder | What it holds |
|---|---|
| [`crates/core`](crates/core) | Models, tokenizers, training and export |
| [`crates/gpu`](crates/gpu) | The same work on the GPU |
| [`crates/agent`](crates/agent) | Tools, memory, and reading the chain |
| [`crates/scene`](crates/scene) | The 3D language and renderer |
| [`crates/wasm`](crates/wasm), [`crates/cli`](crates/cli), [`desktop`](desktop) | The browser build, the terminal program and the app |
| [`site`](site) | [owlore.xyz](https://owlore.xyz), with a [course in 7 chapters](site/learn) on how a language model works |

Questions and ideas are welcome in [Discussions](https://github.com/OwloreAI/owlore/discussions), and bugs in [Issues](https://github.com/OwloreAI/owlore/issues).

## License

MIT, see [`LICENSE`](LICENSE). Owlore includes work from other projects; their notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
