"""Model client with a reply cache.

Two kinds of model names are understood:

  llama3.3:70b                            a model pulled into a local Ollama server (OLLAMA_URL)
  or:meta-llama/llama-3.3-70b-instruct    a model behind an OpenAI-compatible chat API. LLM_API_BASE is the address of
                                          the server (for example a local vLLM server) and LLM_API_KEY its key, if any.

Every reply is stored under results/cache, keyed by the full request, so the same call is never made twice and a
finished run can be replayed without any model."""
import hashlib
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "llm_cache.jsonl")
# Each process appends to its own shard so that parallel runs never interleave writes; all shards are read at start-up.
SHARD_DIR = os.path.join(os.path.dirname(CACHE_PATH), "cache")

_lock = threading.Lock()
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        shards = [CACHE_PATH] + [os.path.join(SHARD_DIR, n) for n in sorted(os.listdir(SHARD_DIR))] if os.path.isdir(SHARD_DIR) else [CACHE_PATH]
        for path in shards:
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        _cache[rec["key"]] = rec["text"]
                    except (ValueError, KeyError):
                        continue
    return _cache


def chat(model, messages, temperature=0.7, seed=0, num_predict=200):
    """Return the assistant text for `messages`. Identical calls are served from the cache."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    with _lock:
        cache = _load_cache()
        if key in cache:
            return cache[key]
    if model.startswith("or:"):
        name = model[3:]
        reasoning = name.endswith("#reason")  # '<model>#reason' turns the model's reasoning mode on
        text = _remote(name[:-7] if reasoning else name, messages, temperature, seed, num_predict, reasoning=reasoning)
    else:
        req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
        if "error" in data:
            raise RuntimeError(data["error"])
        text = data["message"]["content"]
    with _lock:
        cache[key] = text
        os.makedirs(SHARD_DIR, exist_ok=True)
        with open(os.path.join(SHARD_DIR, f"{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps({"key": key, "model": model, "text": text}) + "\n")
    return text


_MANDATORY_REASONING = set()


def _remote(model, messages, temperature, seed, max_tokens, reasoning=False):
    """Models behind an OpenAI-compatible API, addressed as 'or:<name>'. Address and key come from the environment."""
    base = os.environ.get("LLM_API_BASE")
    if not base:
        raise RuntimeError(f"no cached reply for this call to {model}: set LLM_API_BASE to a server that serves the model "
                           "(see README, Models)")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["LLM_API_KEY"]
    # seed + 1: at least one server rejects seed 0. (The cache key is computed before this, so it is unaffected.)
    def build(mandatory_reasoning):
        # Answers only: hidden reasoning would eat the token budget. A few endpoints refuse to disable reasoning; for those
        # we request the lowest effort and add headroom so the visible answer is not truncated.
        if reasoning:
            return json.dumps({"model": model, "messages": messages, "temperature": temperature, "seed": seed + 1, "usage": {"include": True},
                               "reasoning": {"effort": "medium"}, "max_tokens": max_tokens + 3000}).encode()
        extra = ({"reasoning": {"effort": "low"}, "max_tokens": max_tokens + 1500} if mandatory_reasoning
                 else {"reasoning": {"enabled": False}, "max_tokens": max_tokens})
        return json.dumps(dict({"model": model, "messages": messages, "temperature": temperature, "seed": seed + 1,
                                "usage": {"include": True}}, **extra)).encode()

    body = build(model in _MANDATORY_REASONING)
    for attempt in range(12):
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read())
            if "error" not in data:
                _log_usage(model, data.get("usage") or {})
                text = data["choices"][0]["message"]["content"] or ""
                if text.strip() or attempt >= 2:  # some servers now and then return an empty completion: retry twice, quickly
                    return text
                time.sleep(1)
                continue
            else:
                err = str(data["error"])
        except urllib.error.HTTPError as e:
            detail = e.read()[:300]
            if e.code == 400 and b"Reasoning is mandatory" in detail and model not in _MANDATORY_REASONING:
                _MANDATORY_REASONING.add(model)
                body = build(True)
                continue
            if e.code in (401, 402, 403, 404):  # bad key, no access, unknown model: retrying cannot help
                raise RuntimeError(f"model API HTTP {e.code}: {detail!r}")
            err = f"HTTP {e.code}: {detail!r}"  # a 400 is often transient on a busy server, so try again
        except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
            err = str(e)
        time.sleep(min(90, 2 ** attempt) + (seed % 7))  # patient backoff: upstream 429s can last minutes
    raise RuntimeError(f"model API failed after retries: {err}")


def _log_usage(model, usage):
    """Append the token counts of one call to results/usage.jsonl."""
    with _lock:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        with open(os.path.join(os.path.dirname(CACHE_PATH), "usage.jsonl"), "a") as f:
            f.write(json.dumps({"model": model, "prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")}) + "\n")


_FINAL_RE = re.compile(r"FINAL\s*:\s*\**\(?\s*([A-D])\b", re.IGNORECASE)


def parse_final(text):
    """Extract the last 'FINAL: X' letter; None if the agent produced no parseable answer."""
    hits = _FINAL_RE.findall(text or "")
    return hits[-1].upper() if hits else None


def pmap(fn, items, workers=8):
    """Map fn over items in threads; used where one agent's calls in a round do not depend on each other."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def usage_log():
    """Every logged call, one dict per call: the archived log (results/usage.jsonl.gz) and then any calls made since."""
    import gzip
    base = os.path.join(os.path.dirname(CACHE_PATH), "usage.jsonl")
    for path, opener in ((base + ".gz", gzip.open), (base, open)):
        if os.path.exists(path):
            with opener(path, "rt") as f:
                for line in f:
                    yield json.loads(line)
