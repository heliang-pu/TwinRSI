import numpy as np
import pytest
from twinrsi import decision, physics, rollouts, servo
from twinrsi.common import close, dump, load, sha
from twinrsi.exam import sit

SETTINGS = dict(hz=10, interp_hz=50, speed_percent=50)
CHANNELS = [f"{s}_j{i}" for s in ("left", "right") for i in range(1, 7)]
TRUE = dict(
    delay_s=[0.01] * 12, tau_s=[0.03] * 12, accel_rad_s2=[float(np.radians(240))] * 12,
    range_rad=np.tile(servo.RANGE, 2).tolist(),
)  # fmt: skip


def commands(seed, n=60, fastest=0.12):
    """A slow and a quick swing per joint about the middle of its range: the quick one runs into the acceleration limit.
    ``fastest``: rad between two commands."""
    rng = np.random.default_rng(seed)
    slow, quick = (rng.uniform(lo, hi, 12) for lo, hi in ((0.2, 0.4), (0.7, 1.2)))
    t, phase = np.arange(n)[:, None] / 10, rng.uniform(0, 2 * np.pi, (2, 12))
    x = 0.6 * np.sin(2 * np.pi * slow * t + phase[0]) + 0.12 * np.sin(2 * np.pi * quick * t + phase[1])
    return np.tile(servo.RANGE.mean(0), 2) + x * fastest / np.abs(np.diff(x, axis=0)).max(0)


def traces(p, splits=("fit", "fit", "validation", "test"), model=TRUE, **how):
    p.mkdir()
    rows = []
    for i, split in enumerate(splits):
        u = commands(i, **how)
        np.savez(p / f"{i}.npz", t=np.arange(len(u)) / 10, command=u, actual=servo.predict(model, u, SETTINGS))
        rows.append(dict(file=f"{i}.npz", split=split, sha256=sha(p / f"{i}.npz")))
    dump(p / "manifest.json", dict(units="rad", settings=SETTINGS, channels=CHANNELS, episodes=rows))
    return p


def test_stream_sends_every_command_one_part_before_its_reading():
    u = commands(0)
    x = servo.stream(u, SETTINGS)
    assert len(x) == 59 * 20 + 1
    assert np.allclose(x[16::20], u[1:]) and np.allclose(x[19::20], u[1:])  # on its way for 20 ms when the encoder is read
    assert np.allclose(x[0], u[0] + 0.2 * (u[1] - u[0]))  # the first fifth goes out right after a reading
    assert np.array_equal(x[0:4], np.repeat(x[:1], 4, 0)) and not np.array_equal(x[3], x[4])
    assert np.allclose(servo.stream(u, dict(SETTINGS, interp_hz=0))[:20], u[1])  # no interpolation: the whole way at once
    with pytest.raises(ValueError, match="integration step"):
        servo.stream(u, dict(SETTINGS, interp_hz=30))


def test_response_is_causal_and_within_the_acceleration_limit():
    x = np.zeros((400, 12))
    x[100:] = 1.0  # a jump of 57 degrees
    q, v = servo.follow({k: TRUE[k] for k in servo.KEYS}, x)
    assert np.all(q[:103] == 0) and np.all(q[103] > 0)  # sent at 100, two steps of delay, then one of motion
    assert np.abs(np.diff(v, axis=0)).max() <= TRUE["accel_rad_s2"][0] * servo.STEP + 1e-12
    assert q.max() < 1.01 and abs(q[-1] - 1).max() < 1e-3  # arrives, overshoots by less than 1 % of the jump
    # braking needs v^2 / 2a: a slow planner cannot be faster than the triangle profile
    assert np.argmax(q[:, 0] > 0.5) - 102 >= np.sqrt(1.0 / TRUE["accel_rad_s2"][0]) / servo.STEP - 2


def test_identify_finds_the_planner_and_prefers_one_set_of_numbers(tmp_path):
    p = traces(tmp_path / "logs")
    r = servo.identify(p, tmp_path / "servo")
    m = servo.read(tmp_path / "servo")
    assert r["accepted"] and r["shared"]
    assert r["test"]["candidate"]["max_deg"] < 0.05 < r["test"]["baseline"]["p95_deg"]
    assert np.allclose(m["tau_s"], 0.03) and np.allclose(m["accel_rad_s2"], np.radians(240))
    dump(tmp_path / "servo/servo.json", dict(m, tau_s=[0.01] * 12))
    with pytest.raises(ValueError, match="changed"):
        servo.read(tmp_path / "servo")


def test_top_speed_is_found_where_it_is_reached_and_joints_stop_at_their_range(tmp_path):
    slow = servo.identify(traces(tmp_path / "slow"), tmp_path / "s0") and servo.read(tmp_path / "s0")
    assert "speed_rad_s" not in slow  # nothing in these logs runs into it: no claim
    p = traces(tmp_path / "fast", model=dict(TRUE, speed_rad_s=float(np.radians(85))), fastest=0.25)
    assert servo.identify(p, tmp_path / "s1")["test"]["candidate"]["p95_deg"] < 0.1
    assert abs(np.degrees(servo.read(tmp_path / "s1")["speed_rad_s"]) - 85) < 2.6
    u = np.tile(servo.RANGE.mean(0), (30, 2))
    u[5:, 3] = np.radians(-106.7)  # as in a real log: the arm stays at its stop
    assert np.isclose(np.degrees(servo.predict(TRUE, u, SETTINGS)[-1, 3]), -100, atol=0.01)


def test_only_a_batch_whose_exam_is_over_may_be_fitted(tmp_path):
    logs, p = traces(tmp_path / "logs"), sealed(tmp_path / "sealed")
    with pytest.raises(ValueError, match="still sealed"):
        servo.identify(logs, tmp_path / "early", [p])
    servo.identify(logs, tmp_path / "s0")
    rollouts.exam(p, tmp_path / "s0")
    r = servo.identify(logs, tmp_path / "s1", [p])
    assert r["opened_sha256"] == [sha(p / "manifest.json")] and len(r["validation"]["candidate"]["episodes"]) == 2


def test_a_sealed_batch_is_graded_once(tmp_path):
    book, calls = tmp_path / "exam.json", []

    def grade():
        assert "result" not in load(book)[0]  # on record before the answers are opened
        calls.append(1)
        return 0.5

    assert sit(book, {"m": "a"}, grade) == sit(book, {"m": "a"}, grade) == 0.5 and calls == [1]
    with pytest.raises(ValueError, match="already been used"):
        sit(book, {"m": "b"}, grade)

    def broken():
        raise RuntimeError("stopped half way")

    other = tmp_path / "other.json"
    with pytest.raises(RuntimeError):
        sit(other, {"m": "a"}, broken)
    with pytest.raises(ValueError, match="already been used"):
        sit(other, {"m": "b"}, grade)


def test_only_clean_recordings_with_known_settings():
    row = dict(interp_hz=50.0, speed_percent=50, human_steps=0, qa=dict(review=False, late_frames=0, joint_step_warnings=0))
    assert rollouts.refusal(row, SETTINGS) is None
    for bad in (dict(speed_percent=100), dict(interp_hz=None), dict(human_steps=3), dict(qa=None),
                dict(qa=dict(review=True)), dict(qa=dict(late_frames=1))):  # fmt: skip
        assert rollouts.refusal(dict(row, **bad), SETTINGS)


def sealed(p, n=3):
    (p / "answers").mkdir(parents=True)
    rows = []
    for i in range(n):
        u = commands(100 + i)
        np.savez(p / f"{i}.npz", t=np.arange(len(u)) / 10, command=u)
        np.savez(p / "answers" / f"{i}.npz", actual=servo.predict(TRUE, u, SETTINGS))
        rows.append(dict(file=f"{i}.npz", sha256=sha(p / f"{i}.npz"), answer_sha256=sha(p / "answers" / f"{i}.npz")))
    dump(p / "manifest.json", dict(units="rad", settings=SETTINGS, channels=CHANNELS, absent=[], episodes=rows))
    return p


def test_exam_grades_predictions_made_from_commands(tmp_path):
    servo.identify(traces(tmp_path / "logs"), tmp_path / "servo")
    p = sealed(tmp_path / "sealed")
    rollouts.inputs(p, tmp_path / "in", tmp_path / "servo", every=2)
    files = load(tmp_path / "in/audit.json")["files"]
    assert list(files) == ["0.npz", "2.npz"]
    with np.load(tmp_path / "in/0.npz") as a:
        assert set(a) == {"reference", "baseline", "baseline_q", "baseline_v"}  # no encoder in sight
        assert len(a["baseline_q"]) == 59 * 25 + 1
    r = rollouts.exam(p, tmp_path / "servo", before=tmp_path / "servo")
    assert r["predictors"]["servo_before"] == r["predictors"]["servo"]
    assert r["predictors"]["servo"]["better_than_command"] == 3
    assert r["predictors"]["servo"]["p95_deg"] < 0.05 < r["predictors"]["command"]["p95_deg"]
    np.savez(p / "0.npz", t=np.arange(60) / 10, command=commands(0))
    with pytest.raises(ValueError, match="changed input"):
        rollouts.questions(p)


@pytest.mark.parametrize("replay_error,lead,verdict", [(0.0, 0.5, "accepted"), (0.0, 1.5, "rejected"), (0.2, 0.5, "inconclusive")])
def test_a_replay_must_predict_the_arm_before_it_may_judge(tmp_path, replay_error, lead, verdict):
    """``lead`` 0.5: the candidate halves the tracking error in the replay. 1.5: it makes it worse."""
    from pathlib import Path
    from twinrsi.agent import evolve
    from twinrsi.dynamics import dataset, identify

    p = traces(tmp_path / "logs")
    identify(p, tmp_path / "fir")
    evolve(p, tmp_path / "fir", tmp_path / "agent", rounds=1)
    servo.identify(p, tmp_path / "servo")
    physics.prepare(p, tmp_path / "agent", tmp_path / "in", tmp_path / "servo", ["/World/Coffee"])
    physics.prepare(p, tmp_path / "agent", tmp_path / "again", tmp_path / "servo", ["/World/Coffee"])
    physics.same_inputs(tmp_path / "again", tmp_path / "in")
    bundle = Path(__file__).resolve().parents[1] / "examples/fixture/bundle"
    out = tmp_path / "replay"
    out.mkdir()
    name, _, u, q = dataset(p)[1]["test"][0]
    trial = np.load(tmp_path / "in" / name)
    for label, k in (("baseline", 1.0), ("candidate", lead)):
        np.savez(out / f"{label}_{name}", reference=u, command=trial[label], actual=u + k * (q - u) + replay_error)
    dump(
        out / "result.json",
        dict(passed=lead < 1, episodes={name: {}}, solver="test", absent=["/World/Coffee"],
             job_sha256=sha(bundle / "job.json"), inputs_sha256=sha(tmp_path / "in/audit.json"),
             candidate_sha256=sha(tmp_path / "agent/candidate.py")),  # fmt: skip
    )
    r = decision.decide(bundle, tmp_path / "agent", tmp_path / "in", out, tmp_path / "decision.json", p)
    assert r["verdict"] == verdict and r["selected"] == ("candidate.py" if verdict == "accepted" else "baseline.py")
    assert r["replay_trust"]["trusted"] == (replay_error == 0)


def test_close_allows_rounding_only():
    a = {"x": [1.0, 2.0], "n": 3, "s": "a", "b": True}
    assert close(a, {"x": [1.0 + 1e-9, 2.0], "n": 3, "s": "a", "b": True})
    for bad in ({"x": [1.1, 2.0]}, {"n": 4}, {"s": "b"}, {"b": 1}, {"x": [1.0]}):
        assert not close(a, {**a, **bad})
    assert not close(a, {k: a[k] for k in ("x", "n")})
