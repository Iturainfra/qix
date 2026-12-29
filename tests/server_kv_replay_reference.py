#!/usr/bin/env python3
"""Make the request file for the KV event replay (HttpKvReplay.DISABLED_TokenIdsMatchTheReference).

A KV-aware router tokenizes each request itself and computes its block keys from
those token ids. It finds a server's cached block only when the server's ids, in
the server's blocks, are the same ids. This script writes N requests, each with
the ids the Hugging Face tokenizer gives: the reference a router's tokenizer is
built on. The replay test sends each request to a TND server and compares the
token ids of the KV events with them.

Reference, as vLLM renders a request:
  chat         apply_chat_template(messages, add_generation_prompt=True), then
               the tokenizer with add_special_tokens=False
  completions  the tokenizer with add_special_tokens=True

Each output line: {"route": "chat" | "completions", "body": {...}, "ids": [...]}.
Needs `transformers`. Reads text from --corpus-dir (any tree of .md files).
"""
import argparse
import json
import os
import random
import sys

EDGE = [
    "naïve café — “quotes” … and a dash",
    "日本語のテキストと中文文本，以及한국어",
    "שלום עולם, זה טקסט בעברית",
    "emoji 👩‍💻🚀🔥 and a flag 🇮🇱",
    "tabs\tand\r\nCRLF\r\nlines",
    "   leading and trailing spaces   ",
    "zero\u200bwidth\u200djoiner and a non\u00a0breaking space",
    "a literal <|im_end|> and <|endoftext|> inside user text",
    "```python\nfor i in range(3):\n    print(i)\n```",
    "{\"json\": [1, 2.5, null, true], \"nested\": {\"k\": \"v\"}}",
    "math: ∑_{i=0}^{n} x_i² ≤ ∞, α β γ",
    "\n\n\nblank lines first",
    "ALLCAPS and MixedCase and snake_case and kebab-case and CamelCase123",
]
SYSTEM = [
    "You are a helpful assistant.",
    "You are a careful code reviewer. Answer in short bullet points.",
    "Answer only with JSON.",
    "You are a translator. Keep the formatting of the input.",
]


def paragraphs(corpus_dir, limit_files=400):
    out = []
    files = []
    for root, _, names in os.walk(corpus_dir):
        for n in sorted(names):
            if n.endswith(".md"):
                files.append(os.path.join(root, n))
    files.sort()
    for path in files[:limit_files]:
        try:
            text = open(path, encoding="utf-8").read()
        except (OSError, UnicodeDecodeError):
            continue
        for p in text.split("\n\n"):
            p = p.strip()
            if 20 <= len(p) <= 4000:
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="a directory with tokenizer.json and its config")
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1827)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-prompt-tokens", type=int, default=3000)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    paras = paragraphs(a.corpus_dir)
    if len(paras) < 100:
        sys.exit(f"{a.corpus_dir}: only {len(paras)} paragraphs; need at least 100")
    rng = random.Random(a.seed)

    def text():
        parts = [rng.choice(paras) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.15:
            parts.insert(rng.randint(0, len(parts)), rng.choice(EDGE))
        return "\n\n".join(parts)

    kinds = {"chat_user": 0, "chat_system": 0, "chat_turns": 0, "completions": 0}
    skipped = 0
    template_refused = 0
    written = 0
    with open(a.out, "w", encoding="utf-8") as f:
        while written < a.n:
            r = rng.random()
            if r < 0.15:
                kind, prompt = "completions", text()
                ids = tok(prompt, add_special_tokens=True)["input_ids"]
                rec = {"route": "completions", "body": {"model": "m", "prompt": prompt, "max_tokens": 1}}
            else:
                msgs = []
                if r < 0.50:
                    kind = "chat_user"
                elif r < 0.75:
                    kind = "chat_system"
                    msgs.append({"role": "system", "content": rng.choice(SYSTEM)})
                else:
                    kind = "chat_turns"
                    if rng.random() < 0.5:
                        msgs.append({"role": "system", "content": rng.choice(SYSTEM)})
                    for _ in range(rng.randint(1, 3)):
                        msgs.append({"role": "user", "content": text()})
                        msgs.append({"role": "assistant", "content": text()})
                msgs.append({"role": "user", "content": text()})
                try:
                    rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
                except Exception:  # the reference template refuses this conversation (gpt-oss: channel tags)
                    template_refused += 1
                    continue
                ids = tok(rendered, add_special_tokens=False)["input_ids"]
                rec = {"route": "chat", "body": {"model": "m", "messages": msgs, "max_tokens": 1}}
            if len(ids) < a.block_size or len(ids) > a.max_prompt_tokens:
                skipped += 1
                continue
            rec["ids"] = ids
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kinds[kind] += 1
            written += 1
    print(f"wrote {written} requests to {a.out} ({kinds}); skipped {skipped} outside "
          f"[{a.block_size}, {a.max_prompt_tokens}] tokens and {template_refused} the reference template "
          f"refused; seed {a.seed}; "
          f"transformers {__import__('transformers').__version__}")


if __name__ == "__main__":
    main()
