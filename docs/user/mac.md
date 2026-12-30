# qix on a Mac

qix runs open models on a Mac with Apple silicon, on the Mac's own GPU. Coding tools reach it over the same
OpenAI-compatible HTTP API as the Linux server.

Install it with [Homebrew](#install-it), which builds it on your Mac, or [build it yourself](#build-it). **There is no ready-made
download yet**: a signed app is planned.

## The parts

| Program | What it does |
|---|---|
| `qix-engine` | Loads one model and serves HTTP. It is C++ and Metal: no Python, and no MLX runtime |
| `qix-cli` | The command line |
| `qix-desktop` | A menu bar app with the engine's state, speed and memory |

<img alt="The qix menu bar window: ready, with a model loaded, and a bar for the memory the model and the cache use" src="images/mac-menu.png" width="260">

One background service per user owns the engine. `qix-cli` and the menu bar app both ask that service. So they show the
same model, the same address and the same settings, and a model is never loaded twice.

```mermaid
flowchart LR
    CLI[qix-cli] --> Service[background service]
    App[menu bar app] --> Service
    Service --> Engine[qix-engine]
    Tools[your coding tools] -->|HTTP on 127.0.0.1| Engine
```

## What you need

- A Mac with Apple silicon. An Intel Mac is not supported.
- macOS 14 or later. qix has run on macOS 27 only; older ones are untested.
- Enough memory for the model you choose. `qix-cli models` says whether each one fits this Mac.

## Install it

```bash
brew tap iturainfra/qix https://github.com/Iturainfra/qix
brew install --HEAD iturainfra/qix/qix
qix-cli doctor
```

Homebrew builds the newest source, with the CMake and Rust it needs. On an M4 Max the build took 2 min 21 s, after Homebrew's own
downloads. It installs `qix-cli`, `qix-engine` and the menu bar app. To update, run `brew upgrade --fetch-HEAD
iturainfra/qix/qix`.

Homebrew does not write to your Applications folder. This command puts qix there, with its icon, and it stays right after an update:

```bash
ln -sfn "$(brew --prefix)/opt/qix/qix.app" /Applications/qix.app
```

qix lives in the menu bar, so it has no icon in the Dock. `qix-desktop` in a terminal opens it too.

## Build it

You need Xcode's command line tools, CMake 3.24 or later, and Rust.

```bash
git clone https://github.com/Iturainfra/qix.git && cd qix
cmake -S . -B build-mac -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DTND_DISABLE_CUDA=ON -DTND_ENABLE_METAL=ON -DTND_HTTP_TLS=OFF -DTND_BUILD_TESTS=OFF
cmake --build build-mac --target qix-engine -j "$(sysctl -n hw.ncpu)"
cargo build --release --manifest-path desktop/Cargo.toml
```

`qix-cli` looks for `qix-engine` in its own folder. Name another place with `QIX_ENGINE`:

```bash
export QIX_ENGINE="$PWD/build-mac/csrc/engine/qix-engine"
export PATH="$PWD/desktop/target/release:$PATH"
qix-cli doctor
```

`qix-cli doctor` checks the chip, macOS, the GPU's memory limit, the disk, the engine and the service.

## Choose a model and start it

qix never downloads a model by itself. You see the list, with the size of each model and whether it fits, and you pick.

```bash
qix-cli models                    # what is on this Mac, and what you can download
qix-cli pull qwen2.5-coder-7b     # download the one you chose
qix-cli start qwen2.5-coder-7b    # start it in the background
```

A large file comes over four connections at once. A download that breaks off continues where it stopped. Each file's size and SHA-256 are checked before the model appears in
the list. Models you already have in the Hugging Face cache show up too, when they are in a format the engine runs.

Now point a tool at it:

```bash
eval "$(qix-cli env)"             # sets OPENAI_BASE_URL and OPENAI_API_KEY in this shell
curl "$OPENAI_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-coder-7b", "messages": [{"role": "user", "content": "Write a haiku about a scheduler."}]}'
```

The menu bar app copies the same address with a click. Paste it into your tool as the base URL. It is not a web page, so a browser
shows an error for it. The address stays the same after a restart, unless another program took the port. Then qix picks a new address
and says so.

### The API key is off, and you can turn it on

Out of the box the engine needs no API key. Some tools want something in that field: write any word. `qix-cli env` writes `qix`.

To ask for a key, open **Settings** in the menu bar app and turn on **Require an API key**, or type `qix-cli key on`. A running engine
restarts. qix makes a random key and keeps it in your Keychain. **Copy API key** then stands beside **Copy API address**, and `qix-cli
env` prints the key.

Turn it on when other people use the same Mac, or when you do not trust every program on it.

## Models

| Short name | Download | Size | Good to know |
|---|---|---:|---|
| `qwen2.5-coder-7b` | [`mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-4bit) | 4.3 GB | code. It often writes tool calls in a form its own template does not describe, and those arrive as plain text |
| `gpt-oss-20b` | [`mlx-community/gpt-oss-20b-MXFP4-Q8`](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8) | 12.1 GB | reasoning and tool calls |
| `qwen3.8-27b` | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | 16.1 GB | reasoning and tool calls, text only. Every turn reads the whole conversation again ([Limits](#limits)) |
| `qwen3-8b` | [`mlx-community/Qwen3-8B-4bit`](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | 4.6 GB | general use, reasoning and tool calls |
| `qwen3-0.6b` | [`mlx-community/Qwen3-0.6B-4bit`](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) | 0.4 GB | for a first try |

All five are under the Apache 2.0 licence. The list is `python/tnd/model_aliases.json`, the same file the Linux `qix` command
reads. Any other folder in MLX format runs by its path, such as `./my-model`, when `config.json` names one of these model types:

| `model_type` | Weights |
|---|---|
| `qwen2`, `qwen3` | 4-bit and 8-bit |
| `gpt_oss` | MXFP4 experts, 4-bit or 8-bit for the rest |
| `qwen3_5` (Qwen3.5, 3.6 and 3.8; dense, text only) | 4-bit and 8-bit |

A folder the engine cannot run is refused with a sentence that names the field or the tensor.

## Commands

| Command | What it does |
|---|---|
| `qix-cli models [--json]` | list models: on this Mac, and ready to download |
| `qix-cli pull <name>` | download a model. Ctrl-C stops it and keeps what came |
| `qix-cli rm <name> [--yes]` | delete a model that qix downloaded. It deletes only the files it downloaded, never a model from the Hugging Face cache |
| `qix-cli start [<name or folder>]` | start the engine in the background. It stays until `qix-cli stop` |
| `qix-cli run <name or folder>` | start the engine and stop it on Ctrl-C |
| `qix-cli stop` | stop the engine. Running requests finish first |
| `qix-cli status [--json]` | the model, address, speed, requests and memory |
| `qix-cli env` | the two lines for your shell, with the address and the key, if one is needed |
| `qix-cli key [on\|off]` | say whether requests need an API key, or change it. The app's settings show the same choice |
| `qix-cli logs` | the engine's log |
| `qix-cli doctor` | check this Mac |

`start` and `run` take `--switch` to replace a running model. `run` and `models` work as in the Linux `qix` command.

**Who stops the engine.** An engine from `qix-cli start` stays until `qix-cli stop`, whatever you open or close. An engine
that the app or `qix-cli run` started stops when that program ends. The service ends when nothing needs it.

## Settings

None of these is needed. The service reads the first three when it starts, so run `qix-cli stop` before you change one.

| Variable | Meaning |
|---|---|
| `QIX_ENGINE` | the full path of the `qix-engine` program to use |
| `QIX_MODEL_DIRS` | folders to look for models in, separated by `:` |
| `QIX_PORT` | the port to use |
| `QIX_MODEL` | the model for `qix-cli run` with no name |

The engine chooses the memory for its cache by itself. It takes the limit macOS sets for the GPU and subtracts the weights and
its work buffers.

## What it trusts

- The engine listens on `127.0.0.1` only. `qix-engine` refuses an address other machines can reach, unless it has a key.
- No API key is needed unless you [turn it on](#the-api-key-is-off-and-you-can-turn-it-on). Until then every program on this Mac can use
  the engine, also one of another user of the Mac.
- With the key on, every request needs it. Programs you run yourself can still ask qix for it, as `qix-cli env` does. Without the key,
  `/health` answers only whether the engine is up. When another program took the port, qix also makes a new key, because the old one may
  have reached that program.
- Web pages are kept out, with the key on or off. A request with a foreign `Host` or `Origin` gets 403.
- The service's socket is open to your user only.
- The port is kept for qix only while the service runs. On a Mac that several people use, run `qix-cli start` before a tool that has
  the address.
- Downloads come from huggingface.co over https, at a fixed revision, and nothing about you is sent. qix has no telemetry.

## Limits

- One model at a time.
- No speed is published yet.
- Qwen3.8 has recurrent layers, and their state is not saved between requests. So prefix caching is off for it, and each turn of a
  chat reads the whole conversation again.
- Pictures are not read. A model that takes them runs as a text model.
- No https on the Mac: the port is for this machine only.

## One engine for the Mac and Linux

The scheduler, the KV cache's block manager, the HTTP server, the chat templates and the tool-call parsers are the same C++ files
on both systems. Only the part that runs the model differs: Metal on a Mac, CUDA on Linux.

On the Mac, one executor runs every model family. It does not know model names. `config.json` becomes a description, a list of
layers, and each layer has two parts:

| Part | Kinds today | File |
|---|---|---|
| mixer | attention | `csrc/engine/attention_mixer.cpp` |
| | Gated DeltaNet, a recurrent layer | `csrc/engine/gated_delta_mixer.cpp` |
| feed-forward | gated MLP | `csrc/engine/gated_mlp_ffn.cpp` |
| | experts | `csrc/engine/expert_ffn.cpp` |

### Add a model family

1. Write a reader in `csrc/engine/model_spec.cpp`: a short function that turns the family's `config.json` into a `ModelSpec`. Add it to
   `readers()` under its `model_type`. Refuse a field you do not support, by name.
2. If every layer is a kind from the table, you are done. Biases, a sliding window, partial rotation and YaRN are data, not code.
3. If the family has a new kind of layer, add one file that implements `Mixer` or `Ffn` (`csrc/engine/metal_layers.h`), and one case in
   `make_mixer` or `make_ffn`. Its GPU code goes beside `csrc/metal/ops.h`.
4. Compare greedy tokens with `mlx-lm` on the same files. Where the two differ, the scores of the two tokens must be nearly equal.

The engine refuses a checkpoint with a tensor that no layer read. So a forgotten part shows up at the first load, not as wrong text.
