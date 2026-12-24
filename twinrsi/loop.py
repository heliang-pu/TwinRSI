"""The whole loop for one task on one station, in one folder.

    twin loop examples/cup-loop.json runs/cup_loop01              calibrate, then improve; stops before the exam
    twin loop examples/cup-loop.json runs/cup_loop01 --rounds 4   go on where it stopped, four more rounds; programs that
                                                                  were put into examples/proposals/ meanwhile go first
    twin loop examples/cup-loop.json runs/cup_loop01 --exam       the exam, once; if it is passed, best.json is written

    logs ----------> servo ----+
    real landings -> landing --+--> measured --> lab: propose, try, keep or drop --> exam --> best.json
    board pictures ------------+        ^                                                       |
                                        +--- recordings of real runs (recorder.py) <--- a person runs it

A step whose result is already there is not repeated. review.md says after every call where things stand. Nothing in here
reaches a robot: a program leaves as a file, and what comes back are recordings.
"""

import argparse
from pathlib import Path
import numpy as np
from . import improve, landing, measured, servo
from .common import dump, load, require, sha


def run(spec, out, rounds=None, sit=False):
    cfg, here = load(spec), spec.resolve().parent
    out = out.resolve()

    def path(key):
        return (here / cfg[key]).resolve()

    book = out / "loop.json"
    if book.exists():
        require(load(book)["spec_sha256"] == sha(spec), f"{spec} changed since {out} was started: use a new folder")
    else:
        out.mkdir(parents=True, exist_ok=False)
        dump(book, dict(spec=str(spec.resolve()), spec_sha256=sha(spec), simulation_only=True, physical_authorization=False))

    def step(name, result, work):
        folder = out / name
        if (folder / result).exists():
            print(f"{name}: done before", flush=True)
            return
        require(not folder.exists(), f"{folder} was not finished: move it away, then start again")
        print(f"{name}: running", flush=True)
        work(folder)

    step("servo", "result.json", lambda to: servo.identify(path("logs"), to, [(here / b).resolve() for b in cfg.get("opened", [])]))
    require(load(out / "servo/result.json")["accepted"], "the servo model was not accepted: more logs are needed first")
    step("landing", "result.json", lambda to: landing.measure(path("landing"), to, out / "servo"))
    step("measured", "measured.json", lambda to: measured.calibrate(path("calibration"), to, out / "servo", out / "landing"))
    step("lab", "history.json", lambda to: improve.start(to, path("program"), out / "servo", out / "measured", path("scene")))
    lab = improve.Lab(out / "lab")
    if sit:
        release(lab, out)
    else:
        folder = path("proposals") if "proposals" in cfg else None
        improve.evolve(lab, cfg["rounds"] if rounds is None else rounds, **cfg.get("proposer", {}), folder=folder)
    improve.report(lab)  # lab/report.json, for whoever writes the next proposal
    (out / "review.md").write_text(review(lab, out), encoding="utf-8")
    print(out / "review.md")


def passed(result):
    """Better where something breaks, on the usual places and on new ones, and no worse on the station as measured."""
    same, new, station = (result[k]["duel"] for k in ("same_area", "new_places", "as_measured"))
    return bool(
        same["saves"] > same["spoils"] and same["p"] < improve.LUCK
        and new["saves"] >= new["spoils"] and station["saves"] >= station["spoils"]
    )  # fmt: skip


def release(lab, out):
    result = improve.exam(lab)
    if passed(result):
        dump(out / "best.json", dict(lab.program(lab.best), name=f"{out.name} round {lab.best}"))


def review(lab, out):
    """Where things stand, for a person."""
    history, best = lab.history, lab.best
    m = measured.read(out / "measured")
    lines = [f"# {out.name}", "", "全部是离线仿真，没有动过真机。", "", "## 标定", "", *_measurements(m), ""]
    seen, duel = m["geometry"]["inside_90"], m["place_error_mm"]["check"]
    lines += [f"标定板照片用了 {m['geometry']['pictures']} 张。误差范围按 90% 给，没见过的照片实际有 {seen['this']:.0%} 落在里面。"
              f"把每个角点都当成独立测量的话，只有 {seen['corners_independent']:.0%}。", ""]  # fmt: skip
    lines += [f"标定板照片单独预测的放杯偏差是 {_mm(duel['landing_from_pictures_mm'])}，{duel['landings']} 次真机放杯看到的是 "
              f"{_mm(duel['landing_seen_mm'])}，{'两者相符' if duel['agree'] else '两者不符，误差范围已放宽'}。", ""]  # fmt: skip
    lines += ["## 改进", "", "dev 和 validation 是加了人为干扰的工位，station 是按标定结果抽的工位。", "",
              "| 轮 | 谁提的 | 改了什么 | dev | station | validation | 结论 |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for h in history:
        scores = (f"{h[k]['good']}/{h[k]['goes']}" if h.get(k, {}).get("goes") else "" for k in ("dev", "station", "validation"))
        by_chance = h["author"] == "random edits"  # its idea is always the same sentence: say what it changed
        what = (not by_chance and h.get("idea")) or "；".join(h.get("changes", [])) or "起点"
        who = {"given": "原来的程序", "random edits": "随机改动"}.get(h["author"], h["author"])
        lines.append("| " + " | ".join([str(h["round"]), who, what.replace("|", "/"), *scores, _verdict(h["verdict"])]) + " |")
    lines += ["", f"现在最好的是第 {best} 轮。", "", "## 考试", ""]
    book = lab.root / "exam.json"
    if not book.exists():
        lines += ["还没考。考题没有人看过，只能考一次：`twin loop 配置 目录 --exam`。考完这个目录就不能再改程序。", ""]
        return "\n".join(lines)
    result = load(book)[0]["result"]
    lines += ["| 考题 | 第 0 轮 | 最好的一轮 | 95% 把握至少 | 救回 / 弄坏 |", "|---|---|---|---|---|"]
    names = dict(same_area="有干扰，杯子在常见位置", new_places="有干扰，杯子在没试过的位置", as_measured="按标定结果抽的工位")
    for k, name in names.items():
        r = result[k]
        lines.append(f"| {name} | {r['first']['good']}/{r['first']['goes']} | {r['best']['good']}/{r['best']['goes']} "
                     f"| {100 * r['best']['at_least']:.1f}% | {r['duel']['saves']} / {r['duel']['spoils']} |")  # fmt: skip
    lines += ["", "通过，程序在 `best.json`。上真机前仍要有人确认。" if passed(result) else "没有通过，不发布程序。", ""]
    return "\n".join(lines)


def _measurements(m):
    place, arm, cup = m["place_error_mm"], m["servo"], m["cup"]
    s, (late, slow, hard) = np.sqrt(np.diag(place["cov"])), np.sqrt(np.diag(arm["cov"]))
    delay, tau, accel = arm["best"][0], np.exp(arm["best"][1]), np.degrees(np.exp(arm["best"][2]))
    rows = [(f"相机和手臂在{name}差多少，x、y", "{:+.1f}、{:+.1f} 毫米".format(*place["mean"][i : i + 2]),
             "{:.1f}、±{:.1f} 毫米".format(*s[i : i + 2])) for i, name in ((0, "托盘"), (2, "出液口"))]  # fmt: skip
    rows += [("手臂延迟", f"{1000 * delay:.0f} 毫秒", f"{1000 * late:.1f} 毫秒"), ("手臂时间常数", f"{1000 * tau:.0f} 毫秒", f"{slow:.0%}"),
             ("手臂加速度", f"{accel:.0f} 度/秒²", f"{hard:.0%}"),
             ("杯子在夹持处的半径", f"{cup['rim_mm']['mean']:.1f} 毫米", f"{cup['rim_mm']['sigma']:.1f} 毫米")]  # fmt: skip
    return ["| 量 | 最可能值 | 一个标准差 |", "|---|---|---|", *(f"| {a} | {b} | ±{c} |" for a, b, c in rows)]


def _verdict(text):
    if text == "accepted":
        return "留下"
    return "没过 " + text.removeprefix("rejected on ") if text.startswith("rejected") else "不合规则：" + text.removeprefix("refused: ")


def _mm(xy):
    return f"({xy[0]:.1f}, {xy[1]:.1f}) 毫米"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, help="how many rounds this time; default: as many as the spec says")
    p.add_argument("--exam", action="store_true", help="take the exam instead; possible once")
    a = p.parse_args()
    run(a.spec, a.out, a.rounds, a.exam)


if __name__ == "__main__":
    main()
