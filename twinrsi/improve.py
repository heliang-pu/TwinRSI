"""Improve a cup program on the twin: propose, try, compare go by go, keep or drop. The last word is an exam taken once.

    twin improve runs/cup01 start examples/cup-live.json --servo runs/servo03 --measured runs/measured01
    twin improve runs/cup01 evolve --rounds 8 --proposals examples/proposals --model qwen2.5vl:3b
                                                            rounds on their own (loop.py does this too)
    twin improve runs/cup01 report                          what a proposer gets to see (also runs/cup01/report.json)
    twin improve runs/cup01 try NEW.json --author NAME      one proposal written by a person or an agent
    twin improve runs/cup01 ask --provider ollama --model qwen2.5vl:3b      one proposal by a language model
    twin improve runs/cup01 search --rounds 4               proposals by random edits, no model needed
    twin improve runs/cup01 exam                            best against first, on worlds nobody has seen

A proposer sees the program, what its own log said in goes that failed, and how a person looking at the bench would judge
the result. It never sees the simulated trouble behind a failure: the real station could not tell either.

A proposal becomes the best only if it passes three sets of worlds (trials.py) one after the other:
  dev          with trouble; the proposer has seen these. It must not spoil more goes than it saves
  station      the station as measured. Not worse either: worlds with invented trouble can teach a program to do worse on the
               real thing (RoboRAS, arXiv 2612.12589, found 59 % with hand-set variation against 74 % with none)
  validation   with trouble, never shown to a proposer. It must save more than it spoils, with less than a 1 % chance of luck
"""

import argparse
import hashlib
import json
import secrets
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import measured
from . import servo as servos
from .common import dump, load, require, sha
from .exam import sit
from .program import ORDER, STEPS, WORDS, check, schema
from .trials import SETS, compare, count, each, goes, reason

LUCK = 0.01
GATE = (("dev", None), ("station", None), ("validation", LUCK))  # None: no worse is enough
MEASURES = ("bench", "engine", "measured", "program", "servo", "skill", "trials")  # modules that decide how a go turns out


def ruler():
    """One hash over the code that measures. Results from before and after a change to it do not belong together."""
    here = Path(__file__).parent
    return hashlib.sha256("".join(sha(here / f"{m}.py") for m in MEASURES).encode()).hexdigest()


class Lab:
    def __init__(self, root):
        self.root = root
        self.cfg = load(root / "lab.json")
        self.measured = measured.read(self.cfg["measured"])
        self.servo = servos.read(Path(self.cfg["servo"]))
        require(self.cfg["pins"] == pins(self.cfg), "servo, station, scene or simulator changed: start a new lab")
        first = self.cfg["exam_block"] * 1_000_000
        self.exams = {"same_area": dict(seeds=range(first, first + 480)),
                      "new_places": dict(seeds=range(first + 500_000, first + 500_240), new_places=True),
                      "as_measured": dict(seeds=range(first + 700_000, first + 700_240), stress=False)}  # fmt: skip

    def rows(self, name, program, seeds):
        """Results of a program on a set of worlds, kept on disk."""
        file = self.root / name / f"{seeds}.jsonl"
        if not file.exists():
            worlds = (SETS | self.exams)[seeds]
            rows = goes(program, self.measured, self.cfg["scene"], self.servo, **worlds)
            file.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        rows = [json.loads(x) for x in file.read_text().splitlines()]
        broken = sum(str(r["why"]).startswith("void") for r in rows)
        require(broken <= 0.01 * len(rows), f"the simulation broke down in {broken} goes")
        return rows

    @property
    def history(self):
        return load(self.root / "history.json")

    @property
    def best(self):
        return next(h["round"] for h in reversed(self.history) if h["verdict"] == "accepted")

    def program(self, n):
        return load(self.root / f"round_{n:02d}" / "program.json")


def pins(cfg):
    return dict(servo=sha(Path(cfg["servo"]) / "servo.json"), measured=sha(Path(cfg["measured"]) / "measured.json"),
                scene=sha(cfg["scene"]), simulator=ruler())  # fmt: skip


def start(root, program, servo, station, scene):
    program = check(load(program))
    root.mkdir(parents=True, exist_ok=False)
    cfg = dict(servo=str(servo), measured=str(station), scene=str(scene), simulation_only=True)
    # every lab draws exam worlds of its own, so no lab can have practised on another one's
    dump(root / "lab.json", dict(cfg, pins=pins(cfg), exam_block=1 + secrets.randbelow(10**9)))
    (root / "round_00").mkdir()
    dump(root / "round_00/program.json", program)
    lab = Lab(root)
    scores = {s: count(lab.rows("round_00", program, s)) for s, _ in GATE}
    dump(root / "history.json", [dict(round=0, author="given", verdict="accepted", **scores)])
    _show(0, "given", scores, "start")
    return lab


def _show(n, author, scores, verdict):
    line = "  ".join(f"{k} {v['good']}/{v['goes']}" for k, v in scores.items())
    print(f"round {n}  {author}:  {line}  {verdict}", flush=True)


def report(lab, examples=2):
    """What a proposer may know."""
    program = lab.program(lab.best)
    rows = lab.rows(f"round_{lab.best:02d}", program, "dev")
    groups = defaultdict(list)
    for r in rows:
        if r["why"]:
            groups[reason(r["why"])].append(dict(judged=r["why"], seconds=r["seconds"], log=r["log"]))
    good = [r["off_mm"] for r in rows if r["why"] is None]
    out = dict(
        program=program,
        goes=len(rows),
        good=len(good),
        good_on_the_station_as_measured="{good}/{goes}".format(**next(h for h in lab.history if h["round"] == lab.best)["station"]),
        mean_mm_beside_the_spout_when_good=round(float(np.mean(good)), 1),
        misses=[dict(count=len(v), reason=k, examples=v[:examples]) for k, v in sorted(groups.items(), key=lambda x: -len(x[1]))],
        tried=[{k: h.get(k) for k in ("round", "verdict", "idea", "changes")} | {"good_on_dev": h["dev"]["good"]} for h in lab.history[1:]],
        language=dict(steps=STEPS, words=WORDS, must_appear_in_order=ORDER),
    )  # fmt: skip
    dump(lab.root / "report.json", out)
    return out


def changes(old, new):
    """What is different, step by step."""

    def flat(p):
        seen, out = defaultdict(int), {}
        for s in p["steps"]:
            seen[s["do"]] += 1
            out[s["do"] + ("" if seen[s["do"]] == 1 else f" {seen[s['do']]}")] = {k: v for k, v in s.items() if k != "do"}
        return out

    a, b = flat(old), flat(new)
    out = [f"+ {k} {json.dumps(b[k])}" for k in b if k not in a] + [f"- {k}" for k in a if k not in b]
    for k in a.keys() & b.keys():
        out += [f"{k}.{n}: {a[k].get(n)} -> {b[k].get(n)}" for n in a[k].keys() | b[k].keys() if a[k].get(n) != b[k].get(n)]
    return sorted(out)


def attempt(lab, proposal, author, idea="", **note):
    """One round: is this program better than the best so far? ``note`` goes into the history as it is."""
    history, best = lab.history, lab.best
    require(not (lab.root / "exam.json").exists(), "the exam is over: start a new lab")
    entry = dict(round=len(history), author=author, idea=str(idea)[:600], against=best, **note)
    try:
        program = check(proposal)
    except (ValueError, KeyError, TypeError) as why:
        entry.update(verdict=f"refused: {why}", dev=dict(good=0, goes=0))
        dump(lab.root / "history.json", history + [entry])
        print(f"round {entry['round']}  {author}:  {entry['verdict']}")
        return entry
    old, name = lab.program(best), f"round_{entry['round']:02d}"
    entry["changes"] = changes(old, program)
    if not entry["changes"]:
        entry.update(verdict="refused: nothing changed", dev=dict(good=0, goes=0))
        dump(lab.root / "history.json", history + [entry])
        print(f"round {entry['round']}  {author}:  {entry['verdict']}", flush=True)
        return entry
    (lab.root / name).mkdir()
    dump(lab.root / name / "program.json", program)
    entry["verdict"] = "accepted"
    for seeds, luck in GATE:
        new = lab.rows(name, program, seeds)
        duel = compare(lab.rows(f"round_{best:02d}", old, seeds), new)
        entry[seeds] = dict(count(new), against_best=duel)
        if duel["saves"] < duel["spoils"] or (luck and not (duel["saves"] > duel["spoils"] and duel["p"] < luck)):
            entry["verdict"] = f"rejected on {seeds}"
            break
    dump(lab.root / "history.json", history + [entry])
    _show(entry["round"], author, {k: entry[k] for k, _ in GATE if k in entry}, entry["verdict"])
    return entry


def waiting(lab, folder):
    """Programs that a person or an agent put into ``folder`` and this lab has not tried yet, by file name."""
    tried = {h.get("file_sha256") for h in lab.history}
    return [f for f in sorted(Path(folder).glob("*.json")) if sha(f) not in tried]


def from_file(lab, file, author=None, idea=""):
    """A complete program in a file; its name says what the idea is."""
    try:
        proposal = load(file)
    except ValueError:
        proposal = None  # refused, like anything else that is not a program
    if isinstance(proposal, dict):
        idea = idea or proposal.get("name", "")
    return attempt(lab, proposal, author or file.name, idea, file_sha256=sha(file))


TASK = """You improve a robot program that carries a paper cup from a tray to under the spout of a coffee machine. OFFLINE simulation only. Return JSON only: {"idea": "one sentence", "steps": [...]}, the complete new list of steps.
A step is {"do": name, setting: number, ..., "retry": null or {"from": step name, "times": 1..3}}. "language" below lists every step with (default, lowest, highest) of each setting. The steps in must_appear_in_order appear exactly once each, in that order; check_grip (after close), check_open (after release), check_place and adjust (after home) may be added. With a retry the program goes on from the named step (the same or an earlier one) after a failure; a step that retries from itself after the arm fell behind stands still and then finishes.
"misses" shows how often and why the present program failed, with its own log. "tried" lists earlier proposals; do not repeat them. Fix the most frequent reasons first and change nothing without a reason."""  # fmt: skip


def propose(lab, provider, model, cpu):
    """A language model's proposal through providers.py: (program, idea)."""
    from . import providers

    n = len(lab.history)
    prompt = TASK + "\n" + json.dumps(report(lab, examples=1), ensure_ascii=False)
    record = providers.generate(provider, model, prompt, n, schema=schema(), tokens=2500, context=12288, cpu=cpu, timeout=900)
    dump(lab.root / f"answer_{n:02d}.json", record)
    try:
        answer = json.loads(record["response"])
        steps = [{k: v for k, v in s.items() if (k, v) != ("retry", None)} for s in answer["steps"]]
    except (ValueError, KeyError, TypeError, AttributeError):
        answer, steps = dict(idea="no usable answer"), None
    return dict(steps=steps), str(answer.get("idea", ""))


def ask(lab, provider, model, cpu):
    proposal, idea = propose(lab, provider, model, cpu)
    return attempt(lab, proposal, f"{provider}/{model}", idea)


def edits(program, rng, n):
    """Random neighbours of a program: numbers moved, retries added, checks put in."""
    out = []
    while len(out) < n:
        steps = json.loads(json.dumps(program["steps"]))
        for _ in range(rng.integers(1, 4)):
            i = int(rng.integers(len(steps)))
            kind, numbers = steps[i]["do"], STEPS[steps[i]["do"]]
            what = rng.choice(["number", "number", "retry", "check"])
            if what == "number":
                k = str(rng.choice(list(numbers)))
                _, low, high = numbers[k]
                v = float(np.clip(steps[i][k] + rng.normal() * (high - low) / 4, low, high))
                steps[i][k] = round(v) if k in ("pictures", "times") else round(v, 3)
            elif what == "retry":
                steps[i]["retry"] = {"from": str(rng.choice([kind, "look"])), "times": int(rng.integers(1, 4))}
            else:
                extra, after, back = (("check_grip", "lift", "look"), ("check_open", "release", "release"),
                                      ("adjust", "home", "adjust"))[rng.integers(3)]  # fmt: skip
                if all(s["do"] != extra for s in steps):
                    at = 1 + next(k for k, s in enumerate(steps) if s["do"] == after)
                    steps.insert(at, {"do": extra, "retry": {"from": back, "times": 2}})
        out.append(check(dict(name=program["name"], steps=steps)))
    return out


def search(lab, rounds, width=10, sample=60):
    """Each round: ``width`` random edits on the first development worlds, the best of them goes through the gate."""
    for _ in range(rounds):
        n = len(lab.history)
        old = lab.program(lab.best)
        base = lab.rows(f"round_{lab.best:02d}", old, "dev")[:sample]
        new = edits(old, np.random.default_rng(n), width)
        rows = each(new, lab.measured, lab.cfg["scene"], lab.servo, SETS["dev"]["seeds"][:sample])
        duels = [compare(base, r) for r in rows]
        k = max(range(width), key=lambda i: duels[i]["saves"] - duels[i]["spoils"])
        entry = attempt(lab, new[k], "random edits", f"best of {width} random edits on {sample} development worlds")
    return entry


def evolve(lab, rounds, provider="ollama", model=None, cpu=False, patience=4, folder=None):
    """Rounds without anybody watching. Programs waiting in ``folder`` go first. Then the language model proposes, if there
    is one; after a proposal that led nowhere a random search gets its turn. Ends early after ``patience`` rounds of these
    two in a row without a better program."""
    require(not (lab.root / "exam.json").exists(), "the exam is over: start a new lab")
    idle = 0
    for _ in range(rounds):
        files = waiting(lab, folder) if folder else []
        if files:
            from_file(lab, files[0])
            continue
        proposal = None
        if model and idle % 2 == 0:
            try:
                proposal, idea = propose(lab, provider, model, cpu)
            except (OSError, RuntimeError, ValueError) as why:  # no service, no key, half an answer
                print(f"no proposal from {provider}/{model}: {why}", flush=True)
        entry = attempt(lab, proposal, f"{provider}/{model}", idea) if proposal else search(lab, 1)
        idle = 0 if entry["verdict"] == "accepted" else idle + 1
        if idle == patience:
            print(f"{patience} rounds without a better program: stopping", flush=True)
            break


def exam(lab):
    """The best program against the first one, once."""
    names = ("round_00", f"round_{lab.best:02d}")
    require(lab.best, "nothing better than the first program yet: keep the exam")

    def grade():
        out = {}
        for seeds in lab.exams:
            old, new = (lab.rows(n, load(lab.root / n / "program.json"), seeds) for n in names)
            out[seeds] = dict(first=count(old), best=count(new), duel=compare(old, new))
        return out

    candidate = {n: sha(lab.root / n / "program.json") for n in names} | lab.cfg["pins"]
    result = sit(lab.root / "exam.json", candidate, grade)
    for seeds, r in result.items():
        print(f"{seeds}: first {r['first']['good']}/{r['first']['goes']}  best {r['best']['good']}/{r['best']['goes']}"
              f"  saves {r['duel']['saves']} spoils {r['duel']['spoils']}")  # fmt: skip
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("start")
    s.add_argument("program", type=Path)
    s.add_argument("--servo", type=Path, required=True)
    s.add_argument("--measured", type=Path, required=True)
    s.add_argument("--scene", type=Path, default=Path("runs/piper/bundle/scene.usda"))
    sub.add_parser("report")
    s = sub.add_parser("try")
    s.add_argument("program", type=Path)
    s.add_argument("--author", required=True)
    s.add_argument("--idea", default="")
    for name in ("ask", "evolve"):
        s = sub.add_parser(name)
        s.add_argument("--provider", default="ollama")
        s.add_argument("--model", required=name == "ask", help="without one, evolve only searches at random")
        s.add_argument("--cpu", action="store_true", help="keep a local model off the GPU")
    s.add_argument("--rounds", type=int, default=8)
    s.add_argument("--proposals", type=Path, help="a folder with programs to try first")
    s = sub.add_parser("search")
    s.add_argument("--rounds", type=int, default=3)
    sub.add_parser("exam")
    a = p.parse_args()
    if a.what == "start":
        start(a.root, a.program, a.servo, a.measured, a.scene)
        return
    lab = Lab(a.root)
    if a.what == "report":
        print(json.dumps(report(lab), indent=1, ensure_ascii=False))
    elif a.what == "try":
        from_file(lab, a.program, a.author, a.idea)
    elif a.what == "ask":
        ask(lab, a.provider, a.model, a.cpu)
    elif a.what == "evolve":
        evolve(lab, a.rounds, a.provider, a.model, a.cpu, folder=a.proposals)
    elif a.what == "search":
        search(lab, a.rounds)
    else:
        exam(lab)


if __name__ == "__main__":
    main()
