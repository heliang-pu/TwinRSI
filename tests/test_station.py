"""The calibrated station and the loop around it, on made-up data: no robot, no simulator, no recordings needed."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from twinrsi import geometry, improve, loop, measured, program, recorder, servo, trials
from twinrsi.common import dump, load

URDF = """<robot name="arm">{}</robot>"""
JOINT = """<joint name="joint{}" type="revolute"><origin xyz="{}" rpy="{}"/><axis xyz="0 0 1"/></joint>"""
ORIGINS = [("0 0 0.123", "0 0 0"), ("0 0 0", "1.5708 -0.1359 -3.14159"), ("0.28503 0 0", "0 0 -1.7939"),
           ("-0.021984 -0.25075 0", "1.5708 0 0"), ("0 0 0", "-1.5708 0 0"), ("0 -0.091 0", "1.5708 0 0")]  # fmt: skip
MOUNT = geometry.pose(geometry.turned(np.array([0.1, 0.5, 1.4])), [-0.06, 0.01, 0.03])
BOARD = geometry.pose(geometry.turned(np.array([3.0, 0.1, 0.1])), [0.40, -0.20, -0.02])
MODEL = dict(delay_s=[0.015] * 6, tau_s=[0.025] * 6, accel_rad_s2=[np.radians(280)] * 6, speed_rad_s=np.radians(85),
             range_rad=servo.RANGE.tolist(), settings=dict(hz=10, interp_hz=50, speed_percent=50))  # fmt: skip


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    file = tmp_path_factory.mktemp("arm") / "arm.urdf"
    file.write_text(URDF.format("".join(JOINT.format(i, *o) for i, o in enumerate(ORIGINS, 1))))
    return geometry.drawing(file)


def pictures(arm, n=26, zeros=(0, 0, 0, 0), joint_deg=0.2, seed=0, board=BOARD):
    """What the wrist camera sees when every joint is a little off its reading, differently in each posture."""
    r = np.random.default_rng(seed)
    q = np.radians([-20, 75, -70, 0, 25, 0]) + r.normal(0, 0.35, (n, 6))
    true = q + np.r_[0, np.radians(zeros), 0] + r.normal(0, np.radians(joint_deg), (n, 6))
    seen = geometry.inverse(geometry.flange(arm, true) @ MOUNT) @ board
    noise = np.diag([np.radians(0.015) ** 2 / 3] * 3 + [0.00004**2 / 3] * 3)
    shake = r.multivariate_normal(np.zeros(6), noise, n)
    return geometry.Views(q, seen @ geometry.moved(shake), np.repeat(noise[None], n, 0), 0.07)


# ---- geometry -------------------------------------------------------------------------------------------------------
def test_turns_go_there_and_back():
    w = np.random.default_rng(1).normal(0, 0.8, (50, 3))
    r = geometry.turned(w)
    assert np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3)) and np.allclose(np.linalg.det(r), 1)
    assert np.allclose(geometry.turn_of(r), w)
    m = geometry.pose(r, w)
    assert np.allclose(m @ geometry.inverse(m), np.eye(4))


def test_pictures_count_once_and_the_spread_covers_unseen_ones(arm):
    inside, naive, wrong = [], [], []
    for seed in range(4):
        fit, report = geometry.calibrate(arm, pictures(arm, seed=seed), MOUNT, BOARD)
        inside.append(report["inside_90"]["this"])
        naive.append(report["inside_90"]["corners_independent"])
        assert report["model"] == "camera and board" and report["widened_by"] >= 1
        assert 0.1 < report["joint_error_deg"] < 0.35  # 0.2 went in
        off = fit.parts(fit.x)[1][:3, 3] - BOARD[:3, 3]
        wrong.append(off @ np.linalg.solve(fit.kappa**2 * fit.cov[9:12, 9:12], off))
    assert np.mean(inside) > 0.8 and np.mean(naive) < 0.2
    assert np.median(wrong) < 6.25  # the board is where the fit says, within its own spread


def test_joint_zeros_are_used_only_when_they_matter(arm):
    fit, report = geometry.calibrate(arm, pictures(arm, zeros=(-2, 2, 1, -2), joint_deg=0.1), MOUNT, BOARD)
    assert report["model"] != "camera and board"
    assert np.allclose(report["zeros_deg"][1:5], [-2, 2, 1, -2], atol=0.7)


def test_a_wrong_board_moves_what_the_cameras_report(arm):
    believed = BOARD.copy()
    believed[:3, 3] += [0.005, -0.002, 0]
    fit = geometry.Fit(arm, MOUNT, BOARD).solve(pictures(arm, joint_deg=1e-4))
    fit.kappa, fit.joint_sigma = 1.0, np.radians(0.2)
    q = np.radians([-20, 75, -70, 0, 25, 0])
    places = [(q, geometry.tool(arm, q)), (q + 0.2, geometry.tool(arm, q + 0.2))]
    mean, cov = geometry.disagreement(fit, believed, places)
    assert np.allclose(mean, [0.005, -0.002, 0.005, -0.002], atol=2e-4)  # they put everything 5 mm further out
    assert np.all(np.linalg.eigvalsh(cov) > 0) and 0.0003 < np.sqrt(cov[0, 0]) < 0.004


def test_board_pictures_are_read_back(tmp_path):
    cv2 = pytest.importorskip("cv2")
    board = dict(columns=11, rows=8, pitch_m=0.015)
    lens = dict(width=640, height=480, fx=603.0, fy=604.0, cx=323.0, cy=253.0, dist=[0.1, -0.12, 0, 0, -0.3])
    k = np.array([[603.0, 0, 323], [0, 604, 253], [0, 0, 1]])
    r, rows, truth = np.random.default_rng(0), [], []
    corners = np.array([[(c, i, 0) for c in range(11)] for i in range(8)]) * 0.015 - geometry.middle(board)
    for _ in range(12):
        at = geometry.pose(geometry.turned(np.r_[r.normal(0, 0.3, 2), r.normal(0, 0.5)]), [*r.normal(0, 0.02, 2), 0.35])
        px = cv2.projectPoints(corners.reshape(-1, 3), cv2.Rodrigues(at[:3, :3])[0], at[:3, 3], k, np.array(lens["dist"]))[0]
        px = px.reshape(8, 11, 2) + r.normal(0, 0.07, (8, 11, 2))
        cells = {i * 10 + c: [px[i, c], px[i, c + 1], px[i + 1, c + 1], px[i + 1, c]] for i in range(7) for c in range(10) if (i + c) % 2 == 0}
        rows.append(dict(q=[0.0] * 6, markers={str(n): np.array(v).tolist() for n, v in cells.items()}))
        truth.append(at)
    (tmp_path / "views.json").write_text(json.dumps(rows))
    dump(tmp_path / "summary.json", dict(intrinsics=lens))
    views = geometry.read_views(tmp_path, board)
    assert np.abs(views.seen - np.array(truth))[:, :3, 3].max() < 0.0015 and views.corner_px < 0.12


# ---- one file with everything measured --------------------------------------------------------------------------------
def station(**place):
    zero = np.zeros((3, 3)).tolist()
    return dict(
        place_error_mm=dict(mean=[1.0, 0.0, 5.6, 2.0], cov=np.diag([4.0, 4.0, 1.0, 0.25]).tolist(),
                            check=dict(landing_from_pictures_mm=[3.7, 3.2], landing_seen_mm=[5.6, 2.0], landings=4, agree=True)) | place,
        servo=dict(names=list(measured.NAMES), best=measured.response([0.015, 0.025, np.radians(280)]).tolist(),
                   cov=np.diag([1e-6, 0.01, 0.0009]).tolist(), one_log_cov=np.diag([4e-6, 0.01, 0.001]).tolist(), limit=6.251, logs=60),
        cup=dict(rim_mm=dict(mean=31.3, sigma=0.2), height_mm=dict(range=[74, 78]), camera_noise_mm=dict(sigma=0.3)),
        assumed=dict(cup_mass_g=[8, 12], grip_friction=[0.5, 1.0], stand_friction=[0.2, 0.5]),
        geometry=dict(pictures=26, model="camera and board", inside_90=dict(this=0.88, corners_independent=0.0)), zero=zero,
    )  # fmt: skip


def test_only_what_both_halves_agree_on_belongs_to_a_recording():
    r = np.random.default_rng(0)
    own, luck = r.normal(0, [0.003, 0.1, 0.05], (4000, 1, 3)), r.normal(0, [0.004, 0.2, 0.05], (4000, 2, 3))
    between, within = measured.scatter(own + luck)
    assert np.allclose(np.sqrt(np.diag(between)), [0.003, 0.1, 0.05], rtol=0.15)
    assert np.allclose(np.sqrt(np.diag(within)), np.array([0.004, 0.2, 0.05]) / np.sqrt(2), rtol=0.1)


def test_landings_and_pictures_together():
    pytest.importorskip("scipy")
    ways = np.array([1.0, 0.0]), np.array([1.0, 0.0])
    cov, miss = np.diag([4.0, 4.0, 4.0, 4.0]), np.array([[4.1, 2.3], [6.2, 1.3], [6.3, 2.1], [5.6, 2.2]])
    mean, spread, duel = measured.combine(np.array([0.0, 0.0, 3.7, 3.2]), cov, ways, miss)
    assert duel["agree"] and duel["widened_by"] == 1
    assert np.allclose([mean[2] - mean[0], mean[3]], miss.mean(0), atol=0.4)  # four landings outweigh the pictures ...
    assert spread[2, 2] > miss[:, 0].var(ddof=1) and spread[0, 0] < 4  # ... and still say little about the next one
    *_, duel = measured.combine(np.array([0.0, 0.0, -20.0, 3.2]), cov, ways, miss)
    assert not duel["agree"] and duel["widened_by"] > 1


def test_a_go_draws_one_station_from_the_measured_spreads():
    m = station(cov=[[4, 0, 3.6, 0], [0, 1, 0, 0], [3.6, 0, 4, 0], [0, 0, 0, 1]])
    assert measured.draw(m, np.random.default_rng(3)) == measured.draw(m, np.random.default_rng(3))
    goes = [measured.draw(m, np.random.default_rng(s)) for s in range(3000)]
    tray, spout = (1000 * np.array([g[k] for g in goes]) for k in ("tray_bias", "camera_bias"))
    assert np.allclose(spout.mean(0), [5.6, 2.0], atol=0.15) and np.allclose(spout.std(0), [2, 1], rtol=0.08)
    assert np.corrcoef(tray[:, 0], spout[:, 0])[0, 1] > 0.85  # what has one cause stays together
    assert abs(np.log([g["tau_x"] for g in goes]).std() - 0.1) < 0.01
    assert "+5.6" in measured.describe(m)


# ---- the arm's response, log by log ------------------------------------------------------------------------------------
def wander(n=220, seed=0):
    t = np.arange(n) / 10
    r = np.random.default_rng(seed)
    return np.radians([0, 60, -60, 0, 0, 0]) + 0.4 * np.sin(t[:, None] * r.uniform(0.5, 1.3, 6) + r.uniform(0, 6, 6))


def test_every_log_says_what_its_arm_was_like():
    slow = dict(MODEL, tau_s=[0.035] * 6)
    rows = [(str(i), None, u, servo.predict(m, u, MODEL["settings"])) for i, m in enumerate((MODEL, slow)) for u in [wander(seed=i)]]
    got = servo.estimates(rows, MODEL["settings"], MODEL)
    assert got.shape == (2, 2, 3)
    assert np.allclose(got[0], [0.015, 0.025, np.radians(280)]) and np.allclose(got[1][:, 1], 0.035)
    still = np.repeat(wander()[:1], 220, 0)
    assert len(servo.estimates([("still", None, still, still)], MODEL["settings"], MODEL)) == 0


class FakeArm:
    """An arm with the servo model inside and a clock that only it moves."""

    def __init__(self, model):
        self.now, self.model, self.told, self._speed_percent, self.gripper_width_m = 0.0, model, [], 50, 0.09

    def command(self, q):
        self.told.append((self.now, np.array(q)))

    def read(self):
        if not self.told:
            return wander()[0]
        steps = int(round((self.now - self.told[0][0]) / servo.STEP))
        times, targets = np.array([t for t, _ in self.told]), np.array([q for _, q in self.told])
        at = [np.searchsorted(times, self.told[0][0] + k * servo.STEP + 1e-9, side="right") - 1 for k in range(steps + 1)]
        return servo.follow(self.model, targets[at], start=wander()[0])[0][-1]


def drive(tmp_path, model):
    arm = FakeArm(model)
    path = np.stack([np.interp(np.arange(0, 12, 0.02), np.arange(120) / 10, c) for c in wander(120).T], 1)
    with recorder.recording(arm, tmp_path / "arm.npz", clock=lambda: arm.now) as a:
        a._speed_percent = 50
        a.read()
        lags = []
        for k, q in enumerate(path):
            a.command(q)
            arm.now += 0.02
            if k % 5 == 4:  # as the live program does: read, compare with the target sent last; the next one goes out at once
                lags.append(np.abs(a.read() - q).max())
    return recorder.read_log(tmp_path / "arm.npz"), max(lags)


def test_a_recorded_run_tells_whether_the_arm_is_still_the_same(tmp_path):
    log, lag = drive(tmp_path, MODEL)
    result = recorder.check(log, MODEL, station())
    assert result["servo"]["max_deg"] < 1e-6 and result["targets"] == 600
    assert result["largest_lag_rad"]["measured"] == pytest.approx(lag)  # exactly what the program saw
    assert result["as_calibrated"]["ok"]
    log, _ = drive(tmp_path, dict(MODEL, tau_s=[0.04] * 6, delay_s=[0.025] * 6))
    assert not recorder.check(log, MODEL, station())["as_calibrated"]["ok"]


def test_the_recorder_is_not_in_the_way(tmp_path):
    arm = FakeArm(MODEL)
    with pytest.raises(RuntimeError, match="program stopped"), recorder.recording(arm, tmp_path / "arm.npz") as a:
        a.command(wander()[0])
        a.read()
        a.gripper_note = 7
        raise RuntimeError("program stopped")
    assert arm.gripper_note == 7 and len(recorder.read_log(tmp_path / "arm.npz")["read"]) == 1


# ---- programs, trials, lab ---------------------------------------------------------------------------------------------
STEPS = [dict(do=k) for k in program.ORDER]


def test_programs_can_only_say_what_is_listed():
    full = program.check(dict(steps=STEPS))
    assert program.check(full) == full and full["steps"][1]["pitch_deg"] == 17
    for bad in (STEPS[1:], STEPS + [dict(do="shell")], [dict(do="look", pictures=99), *STEPS[1:]],
                [dict(do="look", retry=dict({"from": "home"}, times=1)), *STEPS[1:]], [dict(do="look", power=1), *STEPS[1:]]):  # fmt: skip
        with pytest.raises(ValueError):
            program.check(dict(steps=bad))


def test_how_much_a_count_proves():
    beta = pytest.importorskip("scipy.stats").beta
    for good, goes in ((239, 240), (240, 240), (88, 100), (1, 480), (464, 480)):
        assert trials.at_least(good, goes) == pytest.approx(beta.ppf(0.05, good, goes - good + 1), abs=1e-9)
    assert trials.at_least(0, 50) == 0


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A lab whose 'simulator' is a rule: more pictures save goes with trouble; a slow reach spoils goes on the station."""

    def goes(program, measured, scene, servo, seeds, stress=True, new_places=False, workers=None):
        look, reach = program["steps"][0], program["steps"][1]
        rows = []
        for s in seeds:
            bad = s % 10 < (4 - look["pictures"]) if stress else (reach["move"] < 0.5 and s % 20 == 0)
            rows.append(dict(seed=int(s), why="no cup in 1 picture" if bad else None, off_mm=1.0, tilt_deg=0.0, bumps={},
                             seconds=12.0, troubles=["bus stall"] if stress else [], world={}, log=[]))  # fmt: skip
        return rows

    def each(programs, measured, scene, servo, seeds, **more):
        return [goes(p, measured, scene, servo, seeds, **more) for p in programs]

    for name, value in dict(goes=goes, each=each, servos=SimpleNamespace(read=lambda p: MODEL)).items():
        monkeypatch.setattr(improve, name, value)
    for folder, file, data in (("servo", "servo.json", MODEL), ("measured", "measured.json", station()), ("scene", "scene.usda", {})):
        (tmp_path / folder).mkdir()
        dump(tmp_path / folder / file, data)
    dump(tmp_path / "first.json", dict(steps=STEPS))
    return improve.start(tmp_path / "lab", tmp_path / "first.json", tmp_path / "servo", tmp_path / "measured", tmp_path / "scene/scene.usda")


def test_a_better_program_is_kept_and_a_worse_station_is_not(lab):
    def with_(pictures, move=0.95):
        return dict(steps=[dict(do="look", pictures=pictures), dict(do="reach", move=move), *STEPS[2:]])

    assert improve.attempt(lab, with_(1), "me")["verdict"].startswith("refused: nothing changed")
    assert improve.attempt(lab, dict(steps=[]), "me")["verdict"].startswith("refused")
    assert improve.attempt(lab, with_(3, move=0.4), "me")["verdict"] == "rejected on station"
    assert improve.attempt(lab, with_(2), "me")["verdict"] == "accepted"
    assert improve.attempt(lab, with_(1), "me")["verdict"] == "rejected on dev"
    assert improve.attempt(lab, with_(2, move=0.9), "me")["verdict"] == "rejected on validation"  # no better, no worse
    assert lab.best == 4
    told = json.dumps(improve.report(lab))
    assert "bus stall" not in told and "240/240" in told  # the proposer is not told what was simulated
    result = improve.exam(lab)
    assert loop.passed(result) and result["same_area"]["best"]["good"] == 384
    with pytest.raises(ValueError, match="exam is over"):
        improve.attempt(lab, with_(3), "me")


def test_rounds_run_on_their_own(lab, monkeypatch):
    def nobody(*_, **__):
        raise RuntimeError("ollama request failed (URLError)")

    from twinrsi import providers

    monkeypatch.setattr(providers, "generate", nobody)
    improve.evolve(lab, 6, "ollama", "some-model", patience=3)
    assert len(lab.history) > 1 and {h["author"] for h in lab.history[1:]} == {"random edits"}


def test_programs_in_the_folder_go_first_and_once(lab, tmp_path):
    folder = tmp_path / "proposals"
    folder.mkdir()
    (folder / "1.json").write_text("not a program")
    dump(folder / "2.json", dict(name="look twice", steps=[dict(do="look", pictures=2), *STEPS[1:]]))
    improve.evolve(lab, 2, folder=folder)
    assert [(h["author"], h["verdict"][:8]) for h in lab.history[1:]] == [("1.json", "refused:"), ("2.json", "accepted")]
    assert lab.history[2]["idea"] == "look twice" and improve.waiting(lab, folder) == []
    improve.evolve(lab, 1, folder=folder)
    assert lab.history[3]["author"] == "random edits"


def test_the_proposals_that_come_with_it_are_programs():
    examples = Path(__file__).parents[1] / "examples"
    for file in [examples / "cup-live.json", *sorted((examples / "proposals").glob("*.json"))]:
        program.check(load(file))


def test_a_changed_simulator_needs_a_new_lab(lab, monkeypatch):
    monkeypatch.setattr(improve, "ruler", lambda: "other")
    with pytest.raises(ValueError, match="start a new lab"):
        improve.Lab(lab.root)


def test_the_loop_goes_on_where_it_stopped(lab, tmp_path, monkeypatch):
    calls = []

    def write(name, file, data):
        def work(*args):
            calls.append(name)
            to = args[1]
            to.mkdir()
            dump(to / file, data)

        return work

    monkeypatch.setattr(loop.servo, "identify", write("servo", "result.json", dict(accepted=True)))
    monkeypatch.setattr(loop.landing, "measure", write("landing", "result.json", {}))
    monkeypatch.setattr(loop.measured, "calibrate", write("measured", "measured.json", station()))
    keys = dict(logs="logs", landing="landing.json", calibration="calibration.json", scene="scene/scene.usda", program="first.json")
    spec = tmp_path / "loop.json"
    dump(spec, dict(keys, rounds=1))
    out = tmp_path / "runs"
    out.mkdir()
    dump(out / "loop.json", dict(spec_sha256=loop.sha(spec)))
    (out / "servo").mkdir()
    dump(out / "servo/servo.json", MODEL)
    dump(out / "servo/result.json", dict(accepted=True))
    loop.run(spec, out, rounds=3)
    told = (out / "review.md").read_text()
    assert calls == ["landing", "measured"] and "还没考" in told and "+5.6、+2.0 毫米 | ±1.0、±0.5 毫米" in told
    assert "| 0 | 原来的程序 | 起点 | 168/240 | 240/240 | 336/480 | 留下 |" in told
    loop.run(spec, out, sit=True) if load(out / "lab/history.json")[-1]["verdict"] == "accepted" else None
    assert calls == ["landing", "measured"]
    dump(spec, dict(keys, rounds=2))
    with pytest.raises(ValueError, match="new folder"):
        loop.run(spec, out)
