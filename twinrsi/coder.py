"""Model proposals for a restricted, side-effect-free Python expression language."""

import ast
import json
from . import providers
from .common import require, dump


def expression(text):
    require(isinstance(text, str) and 0 < len(text) <= 256, "invalid expression length")
    parsed = ast.parse(text.strip(), mode="eval")
    require(sum(1 for _ in ast.walk(parsed)) <= 64, "expression too complex")

    def emit(n):
        if type(n) is ast.Name and n.id in ("d", "prev"):
            return n.id
        if type(n) is ast.Constant and type(n.value) in (float, int) and abs(n.value) <= 5:
            return repr(float(n.value))
        if type(n) is ast.UnaryOp and type(n.op) in (ast.USub, ast.UAdd):
            return ("-" if isinstance(n.op, ast.USub) else "+") + "(" + emit(n.operand) + ")"
        if type(n) is ast.BinOp and type(n.op) in (ast.Add, ast.Sub, ast.Mult):
            return (
                "("
                + emit(n.left)
                + {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(n.op)]
                + emit(n.right)
                + ")"
            )
        if type(n) is ast.Compare and len(n.ops) == 1 and type(n.ops[0]) in (ast.Gt, ast.Lt):
            return (
                "("
                + emit(n.left)
                + (">" if isinstance(n.ops[0], ast.Gt) else "<")
                + emit(n.comparators[0])
                + ")"
            )
        if type(n) is ast.Call and type(n.func) is ast.Name and not n.keywords:
            f = n.func.id
            if f in ("abs", "tanh", "clip", "where") and len(n.args) == (
                3 if f in ("where", "clip") else 1
            ):
                return "np." + f + "(" + ",".join(emit(c) for c in n.args) + ")"
        raise ValueError("outside the policy language")

    require(
        any(isinstance(n, ast.Name) and n.id in ("d", "prev") for n in ast.walk(parsed)),
        "no motion input",
    )
    return emit(parsed.body)


def propose(model, round_id, best, history, out, *, provider="ollama"):
    # Only fit aggregates and evaluated formulas are needed for cloud proposals.
    prompt = """You write a joint tracking correction for OFFLINE simulation. Return JSON only:
{"expressions":["0.45*d","0.40*d+0.15*(d-prev)","0.32*d+0.08*tanh(3*d)"]}.
Propose 6 different complete Python expressions improving the best fit. d is the signed current reference increment in degrees; prev is the preceding increment. The robot lags and often needs positive feed-forward. Try smooth lead around 0.40 to 0.65, braking and reversal damping. The result must be zero at rest. Allowed syntax: d, prev, decimal constants <= 5, + - *, < >, tanh(x), abs(x), clip(x,lo,hi), where(test,a,b). No other variables. No division, attributes, comments, assignment or numpy prefix. Aim to reduce mean and p95 without increasing worst error. Smaller is better. Use feedback below."""
    past = history[-10:]
    if provider != "ollama":
        past = [{k: row[k] for k in ("expr", "mean", "p95", "worst")}
                for row in past if "rejected" not in row]
    feedback = dict(
        best_fit={k: best[k] for k in ("p95_deg", "mean_deg", "max_deg")}, past=past
    )
    record = providers.generate(provider, model, prompt + "\n" + json.dumps(feedback), round_id)
    dump(out / f"model_{round_id}.json", record)
    text = record["response"]
    if provider != "ollama":
        result = json.loads(text)
        require(isinstance(result, dict) and isinstance(result.get("expressions"), list)
                and 1 <= len(result["expressions"]) <= 12
                and all(isinstance(x, str) for x in result["expressions"]),
                "invalid cloud policy response")
        return result["expressions"]
    try:
        result = json.loads(text)
        items = result.get("expressions", []) if isinstance(result, dict) else []
        return items[:12] if isinstance(items, list) else []
    except ValueError:
        return []
