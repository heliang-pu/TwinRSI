"""The language of cup programs: a closed set of steps with bounded numbers, checks and retries.

A program is data (JSON), never code, so it can be written by a model and still do nothing that is not listed here.
examples/cup-live.json is the station's own program of 2026-12-21 in this form; docs/task.md explains the steps.
"""

from .common import require

# step -> number: (default, lowest, highest). Millimetres, degrees, newtons, seconds, m/s; "move" is rad/s.
SPEED, MOVE = (0.10, 0.02, 0.25), (0.95, 0.3, 0.95)
STEPS = {
    "look": dict(pictures=(1, 1, 9)),
    "reach": dict(pitch_deg=(17, 14, 30), steepest_deg=(20, 14, 32), back_mm=(7, -5, 15), pre_mm=(80, 50, 120),
                  up_mm=(65, 50, 75), speed=SPEED, move=MOVE),
    "close": dict(wider_mm=(6, 2, 20), force_n=(1.5, 0.5, 4), lag_mm=(1.5, 0.5, 4), squeeze_mm=(4, 1, 10),
                  slow_s=(0.1, 0, 0.5), hold_s=(0.35, 0.1, 1.5), floor_mm=(52, 45, 58)),
    "lift": dict(up_mm=(45, 20, 100), speed=SPEED),
    "carry": dict(front_mm=(100, 60, 140), gap_mm=(15, 8, 40), speed=SPEED),
    "insert": dict(dx_mm=(0, -20, 20), dy_mm=(0, -20, 20), speed=SPEED),
    "lower": dict(gap_mm=(2, -3, 10), speed=SPEED),
    "release": dict(wider_mm=(12, 4, 33), slow_s=(0, 0, 0.5), hold_s=(0.35, 0.1, 2)),
    "leave": dict(speed=SPEED),
    "home": dict(move=MOVE),
    "check_grip": dict(lost_mm=(2.5, 1, 8)),
    "check_open": dict(within_mm=(4, 1, 8)),
    "check_place": dict(pictures=(1, 1, 9), within_mm=(10, 2, 20)),
    "adjust": dict(pictures=(3, 1, 9), within_mm=(5, 2, 15), times=(1, 1, 2)),
}  # fmt: skip
WORDS = {"insert": dict(aim=("tool", "cup"))}
ORDER = ("look", "reach", "close", "lift", "carry", "insert", "lower", "release", "leave", "home")  # must appear, in order


def check(program):
    """A program with every number filled in, or an error that says what is not allowed."""
    require(isinstance(program, dict) and isinstance(program.get("steps"), list), "a program is an object with steps")
    require(set(program) <= {"name", "steps"}, "only name and steps")
    out = []
    for i, step in enumerate(program["steps"]):
        require(isinstance(step, dict) and step.get("do") in STEPS, f"step {i}: unknown")
        kind = step["do"]
        numbers, words = STEPS[kind], WORDS.get(kind, {})
        full = dict(do=kind)
        extra = set(step) - {"do", "retry"} - set(numbers) - set(words)
        require(not extra, f"step {i} ({kind}): no such setting {sorted(extra)}")
        for k, (default, low, high) in numbers.items():
            v = step.get(k, default)
            require(type(v) in (int, float) and low <= v <= high, f"step {i} ({kind}): {k} must be {low}..{high}")
            full[k] = v
        for k, allowed in words.items():
            full[k] = step.get(k, allowed[0])
            require(full[k] in allowed, f"step {i} ({kind}): {k} must be one of {allowed}")
        if "retry" in step:
            r = step["retry"]
            require(isinstance(r, dict) and set(r) == {"from", "times"}, f"step {i}: retry needs from and times")
            require(type(r["times"]) is int and 1 <= r["times"] <= 3, f"step {i}: 1..3 retries")
            require(r["from"] in [s["do"] for s in out] + [kind], f"step {i}: retry from an earlier step")
            full["retry"] = dict(r)
        out.append(full)
    kinds = [s["do"] for s in out]
    require([k for k in kinds if k in ORDER] == list(ORDER), "needs exactly one each, in order: " + ", ".join(ORDER))
    require(len(out) <= 24, "too long")
    for kind, before in (("check_grip", "close"), ("check_open", "release"), ("check_place", "home"), ("adjust", "home")):
        require(all(before in kinds[:i] for i, k in enumerate(kinds) if k == kind), f"{kind} only after {before}")
    return dict(name=str(program.get("name", ""))[:80], steps=out)


def schema():
    """The shape of a model's answer, for services that can hold a model to one. Bounds are checked by ``check``."""

    def thing(**fields):
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

    retry = dict(anyOf=[dict(type="null"), thing(**{"from": dict(type="string", enum=list(STEPS)), "times": dict(type="integer")})])
    kinds = [
        thing(
            do=dict(type="string", enum=[kind]),
            **{k: dict(type="number") for k in numbers},
            **{k: dict(type="string", enum=list(v)) for k, v in WORDS.get(kind, {}).items()},
            retry=retry,
        )
        for kind, numbers in STEPS.items()
    ]
    return thing(idea=dict(type="string"), steps=dict(type="array", items=dict(anyOf=kinds)))
