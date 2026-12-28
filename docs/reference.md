# Owlore reference

Every command, how each part was checked, how to put the site online, and what does not work yet. The short version is in the [README](../README.md).

- Architectures: llama, mistral, qwen2, qwen3, gemma3 (text)
- Tokenizers: byte-level BPE (GPT-2, Llama 3, Qwen2, SmolLM) and SentencePiece style with byte fallback (Gemma, Llama 2, Mistral)
- Sampling: greedy, temperature, top-k, top-p, repetition penalty

## Usage

```sh
cargo build --release
owlore                                   # terminal interface: pick a model, chat, /fix an answer, /teach, /base, /export
owlore pull HuggingFaceTB/SmolLM2-135M-Instruct   # MODEL is a folder or a Hugging Face id (downloaded once into the home folder)
owlore info|eval|tokenize|predict|bench MODEL ...  # size and memory, loss/perplexity, tokens, next-token odds, speed
owlore generate MODEL --prompt "Hello" [--chat] [--temp 0] [--adapter DIR] [--gpu f32|f16|q8|q4]
owlore chat MODEL
owlore train MODEL data.jsonl --out adapter/ [--full|--scratch] [--steps 200] [--seq 512] [--time 600] [--resume DIR] [--gpu --weights q4]
                                                   # .jsonl: messages / prompt+completion / text; .txt; an X archive (.zip) or tweets.js
owlore export MODEL --adapter adapter/ --gguf model.gguf --weights q8             # or --merged DIR [--dtype bf16]
owlore serve MODEL [--port 8080] [--api-key KEY] [--cors] [--adapter DIR]       # /v1/chat/completions, /v1/completions, /v1/models, a chat page at /
owlore serve MODEL --site site [--port 8090]             # the `site/` page with 4 windows running on a real model (see below)
owlore serve MODEL --price 10 --pay-to 0xWALLET --token 0xTOKEN [--rpc URL] [--chain-id 57073] [--ledger FILE]  # paid answers (see below)
owlore check 0xTOKEN [--rule wallet=3,top=25] [--json]   # read a token on Ink and check it against your rules
owlore check 0xTOKEN --block N            # read it again at the same block: the same result for everybody
owlore watch [--all]                      # follow new launches on Hookit and show those that pass your rules
owlore pc [--json]                        # how large a model this computer can train
owlore 3d make "a red ball on a table" -o ball.phi | owlore 3d render ball.phi -o ball.png | owlore 3d export ball.phi -o ball.glb
owlore version
owlore update                             # replace owlore with the latest release once its SHA-256 matches (needs OWLORE_REPO)
owlore agent MODEL "What is 37*91+12?" [--memory memory.jsonl] [--save runs.jsonl]
owlore remember "Always answer in one sentence" --rule
owlore tools | owlore tool holder_map data.json       # research tools (holder_map, liquidity_check, deployer_trace, flow_scan)
```

MODEL can also be a folder with `config.json` + `tokenizer.json` and one llama.cpp `.gguf` file (Llama, Qwen2, Qwen3;
F32, F16, BF16, Q8_0, Q6_K, Q5_0, Q5_1, Q4_0, Q4_1): its weights are unpacked to f32 and then run like safetensors.

The home folder (models, taught versions in `runs/`, chats in `chats/`) is shared by the terminal interface and the
desktop app: `OWLORE_HOME`, or `%APPDATA%\Owlore`, `~/Library/Application Support/Owlore`, `~/.local/share/owlore`.

**Teaching by correction** (`/fix`, then `/teach`): before it learns, the model reads 24 everyday conversations and notes
its own choices; each step trains the corrected answer while repeating those choices, so it does not forget the rest.
It stops when the loss of every answer is below 0.05.

**Light downloads**: for SmolLM2-135M/360M, Qwen2.5-0.5B and Qwen3-0.6B, `owlore pull` fetches a single Q4_0 GGUF file. If that
file is missing or broken, the full weights are downloaded. `OWLORE_FULL=1` always takes the full weights.

To see it on this computer: `python tools/preview.py`.

**Web page** (`owlore serve MODEL --site site`, open `http://127.0.0.1:8080`): train on text, ask and correct an answer, pick a version,
write export files, and chat with real cache and speed numbers. For this computer only: any address but 127.0.0.1, `--api-key`, `--cors`,
`--gpu` and `--price` are refused, and other sites cannot call its API. Opened without the server (static hosting, for example), the
same page uses sample data and says "SAMPLE DATA".

**Pages** (`site/*.html`, plain files that any static host can serve): Engine, Teach Me (a small model learns a yes/no trick from about 24
answers, or as many as fit in 30 seconds), 3D (the studio in the browser), Try it (correct SmolLM2 or train a model on your own text in the tab,
then take the GGUF), Learn (7 chapters), Roadmap, Community, Token and Download. After changing one, run `python tools/pages.py`: it writes the shared
bar and footer, copies what the pages share with the app, and puts the size and SHA-256 of the downloads in place. GitHub, X and
the token are set in `site/links.js`; while one is empty, its buttons stay hidden.

**Downloads**: `python tools/package.py [app] [cli] [studio] [learn]` builds what `site/download/`, `site/3d/` and `site/learn/` hold, and stops when a file
would carry a path of the computer that built it.

**Desktop app**, besides picking, teaching and exporting models: "Train your eye" (24 old tokens, keep or pass, then see what became
of them), "Make it in 3D", "Can my PC train AI?", an mp4 film of a token report, and Nali in the corner of the screen. Nali wakes up when
you copy a token contract, or when a new launch on Hookit is one you would keep. Both are off until you turn them on; from the clipboard,
only text that is a contract is read.

**3D** (`crates/scene`): a small scene language and its renderer. Its desktop window is built
with `python crates/scene/studio/build.py` (the command for its engine is at the top of that file).

**Browser** (`crates/wasm`): `cargo build --release -p owlore-wasm --target wasm32-unknown-unknown` makes one
`.wasm` with a C ABI (load, chat_prompt, gen_start/gen_next, teach/teach_step, train_step, export_gguf, adapter_json, ...)
to run in a Web Worker.

## On-chain features

All of them only **read** the public chain: Owlore never holds a private key and never makes a transaction.

- **`owlore check`** (also `/check` in the terminal and the "Check a token" page of the desktop app): the largest holders, the top 10,
  wallets linked to each other, insider buys at launch (Hookit tokens), liquidity and its lock, other tokens of the same deployer. The result
  is checked against your rules (`/rules`, `/rule wallet 3`); `/keep` and `/pass` teach Owlore how you judge a token.
  Node: `OWLORE_RPC` (default: the public node of Ink). A free Blockscout key (`/key`, or `OWLORE_EXPLORER_KEY`) adds
  where each wallet's money came from. The ETH price comes from Coinbase/Kraken, or set `OWLORE_ETH_USD`.
- **Paid answers**: `owlore serve --price 0.5 --pay-to 0xWALLET --token 0xTOKEN` charges per answer in an ERC-20 token of your
  choice, paid straight to your wallet. A buyer sends `POST /v1/pay {"answers": 10}` and gets an API key and the exact amount to send;
  once the transfer is 20 blocks deep, the key holds 10 answers. Without a key: `402 Payment Required`. Your own `--api-key` stays free.
  The ledger (`owlore-earnings.json`) only stores the hash of a key. No token is built in: `--token` is required.

## Checks (last run on December 28, 2026; GPU vs CPU, Export, Chat template and Inference on December 27; Windows 10, 7.4 GB RAM, integrated Radeon)

Compared with: torch 2.16, transformers 5.27, peft, gguf-py, llama.cpp b13723. Models: SmolLM2-135M-Instruct,
Qwen2.5-0.5B-Instruct, gemma-3-270m-it.

| Check | Command | Result |
|---|---|---|
| Inference vs Transformers | `python tests/check.py MODEL...` | tokenizer 12/12, greedy 32 tokens 4/4 identical, all three models |
| Chat template + training mask | `python tests/chat_check.py MODEL...` | render 8/8 (Qwen 12/12 with tools), mask 3/3, all three models |
| Gradients vs PyTorch + PEFT | `python tests/grad_check.py` | 18/18 (6 configurations × full / recompute / LoRA), worst relative error 2.5e-6 |
| Export | `python tests/export_check.py LLAMACPP_BIN MODEL...` | the adapter loads in PEFT and the merged model in Transformers with the same loss (within 3e-5); llama.cpp tokenizes 5/5 and greedy F32 2/2 the same; Q8_0/Q4_0 byte-identical to gguf-py in every tensor |
| Server | `python tests/serve_check.py MODEL target/release/owlore` | 18/18 on SmolLM2 and Qwen, including server greedy = `owlore generate` byte for byte, and a second turn from the cache = a fresh read |
| Web page | `python tests/site_check.py MODEL target/release/owlore` | 16/16 on SmolLM2: a lesson (2.482 → 0.036 in 48 s), training on text, switching versions, stopping, Q8_0 and adapter export; a foreign Host/Origin and paths outside `site/` are refused |
| Light download | `python tests/pull_check.py target/release/owlore` | 4/4 with a mock Hub: the light file is used when good, the full weights when it is missing or broken |
| Browser (WASM) | `node tests/wasm_check.mjs owlore_wasm.wasm MODEL "native text" teach` | 12/12 on SmolLM2: greedy matches native (`--temp 0 --repeat 1`), a yes/no trick scores the same twice, `/teach` 16 steps 1.647 → 0.041 and then the taught answer comes out |
| Reading GGUF | `owlore eval` on GGUF folders from `llama-quantize`, SmolLM2 | F32 and F16 loss 3.7794, the same as safetensors; Q8_0 3.7876, Q5_1 3.8804, Q5_0 3.8757, Q4_1 3.8265, Q4_0 3.9034; greedy "Paris" in all but Q4_0 |
| eval / predict | `owlore eval`, `owlore predict` | loss 4.1234 / perplexity 61.77 and "Paris" at 46.93%, the same as Transformers |
| GPU vs CPU | `cargo run --release -p owlore-gpu --example gpu_check -- MODEL f32 f16 q8 q4` | F32/F16 greedy identical, logit error ≤ 6e-6; Q8 mostly matches; Q4 is far off on models this small |
| GPU vs CPU training | `cargo test -p owlore-gpu --test train`, `cargo run --release -p owlore-gpu --example train_check` | 4 small architectures: loss ≤1.5e-7, LoRA gradients ≤1e-5 (f32/f16/Q8/Q4); SmolLM2 20 steps GPU f32 = CPU within 8.9e-6 at each step; Qwen2.5-0.5B QLoRA Q4 fits (peak ~3 GB RAM) |
| `owlore train --gpu --weights q4` | SmolLM2, 12 steps | the adapter loads on the CPU: loss 2.02 → 1.10; `--time` saves the last weights |
| Desktop app (Tauri 2) | `cargo build --release -p owlore-desktop --features selftest`, then run it with `OWLORE_SELFTEST=1` | PASSED in the real window: training on text, chat with the cache (228/243 tokens reused), 2 lesson versions (3.396 → 0.041), reopening, adapter / merged / GGUF export |
| The Windows download | `node tests/download_check.mjs` (takes the zip from owlore.xyz) | PASSED on December 28, 2026: SHA-256 as on the page, 30 training steps in the real window (loss on held-out text 5.8390 → 5.0352 in 5.9 s), the three exports, and the saved version opened again writes the same |
| `owlore check` | the public node of Ink, 4 real Hookit tokens | 34 to 68 seconds each, several at once; EQUI: 2,523 holders from 63,853 transfers, 9 checks. Price and market cap within 0.1% of DexScreener on the two it lists. No token has left the launch curve of the Classic factory yet, so that path is only read, not tested |
| Paid answers | `python tests/pay_check.py MODEL target/release/owlore` (mock node) | 7/7: 402 without a key; unique amounts; underpayment ignored; an exact transfer → exactly 2 answers, also with 6 requests at once; the key is not in the ledger |
| New desktop windows | `cargo build --release -p owlore-desktop --features selftest`, then `python tests/app_check.py` (mock chain) | PASSED: copying a contract, watching launches, the mp4 film, the deck of 24 cards (22 of 23 guessed), changing colour, the PC test, 3D (picture, SVG, DXF) |
| Learning page | `node tests/trick_check.mjs` | 26 examples: 5 → 9, 5 → 8, 5 → 7 right out of 10; exactly the same when repeated |
| `owlore update` and the install scripts | `python tests/update_check.py` | 7/7 with a mock release; `install.sh` was only tested with a fake `uname`, not yet on a real Linux/macOS |
| Unit tests | `cargo test --release` | core 22, agent 16, cli 7, 3d 33, wasm 1, gpu 6 (85), desktop 3 |

Agent on Qwen2.5-0.5B: the model calls `calculator` by itself and correctly answers 3379, in 16 seconds on the CPU.

## Putting the site online

The folder `site` is the whole site. On Cloudflare Pages: no build command, output folder `site`. To change the token's address from
`/admin` without a new upload, bind a KV namespace as `OWLORE` and add a secret `ADMIN_PASSWORD` of 20 characters or more, long and random:
it opens `/admin` (any user name), and whoever has it can change the address every visitor sees. On any other host `/admin` makes a new `links.js` to upload instead.

On your own server, with Caddy and Node 20 or newer: `site` goes to `/srv/owlore/site`; `deploy/server.mjs`, `deploy/set-password.sh`,
`functions/_middleware.js` and a `package.json` with `{"type":"module"}` to `/srv/owlore/service`; `deploy/owlore.service` to
`/etc/systemd/system`; `deploy/Caddyfile` is the part for Caddy. `sudo bash set-password.sh` turns saving on. `node tests/server_check.mjs` tests it.

`node tests/admin_check.mjs` checks who may save, and how buybacks, burns, buys and sells are told apart.

## Known limits

- mistral, qwen3 and Llama 3 rope were only tested on small random models (gradients), not yet on real ones.
- GPU training is LoRA only (not `--full`), and on this AMD iGPU it is slower than the CPU for short sequences (SmolLM2 seq 64: 109 s vs 43 s).
  The f32 model stays in RAM during GPU training. GPU inference does not read `--adapter` yet: merge first with `owlore export --merged`.
- The GPU context is fixed at 2048 tokens.
- The WASM build has one thread (no SharedArrayBuffer): `/teach` on SmolLM2 takes ~2.5 minutes (measured in Node) vs ~1 minute native.
- The terminal interface and the desktop app learn from corrections on the CPU. Hugging Face downloads and drag-and-drop in the desktop app
  are untested; the desktop app is an unsigned .zip without an installer, for Windows only so far; `install.ps1` and `install.sh` only install the terminal program.
- On-chain works on Ink only; the full `check` report is only for tokens launched on Hookit. Payments were tested
  on a mock node, not yet with a real transfer.
- The Mistral and Llama tool-call formats were only checked by unit tests.

## Background paintings

`site/img/{canyon,bay,snow,gold}.webp` are computed from scratch and rendered in Blender, with no photo or anybody else's picture:
`python tools/paint.py [name]` (needs numpy, opencv-python and Blender; about 3 minutes a picture).

## Logo

Nali the owl. Its squares are in `desktop/ui/skins.js`; `python tools/logo.py` rewrites the app icons, the logo on the site, and Nali in the hero.
