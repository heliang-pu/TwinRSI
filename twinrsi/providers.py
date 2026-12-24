"""Explicit model selection. Authentication is kept out of payloads and run artifacts."""

import json
import os
import urllib.error
import urllib.request

from .common import require

KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
SCHEMA = {
    "type": "object",
    "properties": {"expressions": {"type": "array", "items": {"type": "string"}}},
    "required": ["expressions"],
    "additionalProperties": False,
}


def add_options(parser):
    group = parser.add_mutually_exclusive_group()
    for name in ("ollama", *KEYS):
        group.add_argument("--" + name, metavar="MODEL", help=f"use {name} for policy edits")


def override(args):
    for name in ("ollama", *KEYS):
        model = getattr(args, name)
        if model is not None:
            return name, model
    return None


def check(provider, model, *, live=True):
    require(provider in ("ollama", *KEYS), "unknown Coding Agent provider")
    if model is None and provider == "ollama":
        return "bounded_search"
    require(isinstance(model, str) and model.strip() == model and 0 < len(model) <= 192,
            "expected a nonempty model ID")
    if provider == "ollama":
        return model
    if live:
        require(os.environ.get(KEYS[provider], "").strip(), f"set {KEYS[provider]} for {provider}")
    return f"{provider}/{model}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(provider, url, payload, headers, timeout=120):
    request = urllib.request.Request(
        url, data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    handlers = [_NoRedirect()]
    if provider == "ollama":
        handlers.append(urllib.request.ProxyHandler({}))
    try:
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as stream:
            raw = stream.read(1_048_577)
        require(len(raw) <= 1_048_576, "oversized model response")
        reply = json.loads(raw)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{provider} request failed (HTTP {exc.code})") from None
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{provider} request failed ({type(exc).__name__})") from None
    require(isinstance(reply, dict), "expected a model response object")
    return reply


def generate(provider, model, prompt, round_id, *, schema=None, tokens=400, context=4096, cpu=False, timeout=120):
    """One answer. ``cpu`` keeps a local model off a GPU that is busy with something else."""
    check(provider, model)
    if provider == "ollama":
        payload = dict(
            model=model, stream=False, format=schema or "json", keep_alive="2m",
            options=dict(seed=71 + round_id, temperature=0.35, num_predict=tokens, num_ctx=context)
            | (dict(num_gpu=0) if cpu else {}),
            prompt=prompt,
        )
        reply = _post(provider, "http://127.0.0.1:11434/api/generate", payload, {}, timeout)
        text = reply.get("response")
    elif provider == "openai":
        payload = dict(
            model=model, input=prompt, store=False, max_output_tokens=max(tokens, 4096),
            text={"format": dict(type="json_schema", name="policy", strict=True, schema=schema or SCHEMA)},
        )
        reply = _post(provider, "https://api.openai.com/v1/responses", payload,
                      {"Authorization": "Bearer " + os.environ[KEYS[provider]].strip()}, timeout)
        require(reply.get("status") == "completed", "OpenAI response incomplete")
        blocks = [part for item in reply.get("output", []) if item.get("type") == "message"
                  for part in item.get("content", [])]
        require(len(blocks) == 1 and blocks[0].get("type") == "output_text",
                "OpenAI did not return a policy")
        text = blocks[0].get("text")
    else:
        payload = dict(
            model=model, messages=[dict(role="user", content=prompt)], max_tokens=max(tokens, 2048),
            output_config={"format": dict(type="json_schema", schema=schema or SCHEMA)},
        )
        reply = _post(provider, "https://api.anthropic.com/v1/messages", payload,
                      {"x-api-key": os.environ[KEYS[provider]].strip(),
                       "anthropic-version": "2023-06-01"}, timeout)
        require(reply.get("stop_reason") == "end_turn", "Anthropic response incomplete")
        blocks = [part for part in reply.get("content", []) if part.get("type") == "text"]
        require(len(blocks) == 1, "Anthropic did not return a policy")
        text = blocks[0].get("text")
    require(isinstance(text, str) and text.strip(), "empty policy response")
    return dict(provider=provider, model=reply.get("model", model), request=payload, response=text)
