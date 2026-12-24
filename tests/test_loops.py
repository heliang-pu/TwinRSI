from pathlib import Path
import numpy as np
import pytest
from twinrsi.common import load, dump, sha
from twinrsi.dynamics import dataset, identify, predict
from twinrsi.agent import evolve, compile_policy, source, better
from twinrsi.cloud import scale_points
from twinrsi import servo
from twinrsi.physics import prepare
from twinrsi.decision import decide


def make_dataset(p):
    p.mkdir()
    rows = []
    for i, split in enumerate(("fit", "fit", "validation", "test")):
        t = np.arange(45) / 10.0
        u = np.random.default_rng(i).normal(0, 0.01, (len(t), 12)).cumsum(axis=0) + np.tile(servo.RANGE.mean(0), 2)
        f = p / f"{i}.npz"
        q = u - 0.4 * np.diff(u, axis=0, prepend=u[:1])
        np.savez(f, t=t, command=u, actual=q)
        rows.append(dict(file=f.name, split=split, sha256=sha(f)))
    dump(
        p / "manifest.json",
        dict(
            units="rad",
            settings=dict(hz=10, interp_hz=50, speed_percent=50),
            episodes=rows,
            channels=[f"{s}_j{i}" for s in ["left", "right"] for i in range(1, 7)],
        ),
    )


def test_scaled_baseline_and_degeneracy():
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 0.2
    E = np.tile(np.eye(4)[:3], (2, 1, 1))
    with pytest.raises(ValueError, match="degenerate"):
        scale_points(E, poses)
    E[1, 0, 3] = -0.5
    scale, _, _, metrics = scale_points(E, poses)
    assert scale == pytest.approx(0.4)
    assert metrics["center_residual_mm"] == [0, 0]


def test_disjoint(tmp_path):
    p = tmp_path / "data"
    make_dataset(p)
    cfg = load(p / "manifest.json")
    cfg["episodes"][-1].update(cfg["episodes"][0], split="test")
    dump(p / "manifest.json", cfg)
    with pytest.raises(ValueError, match="repeated"):
        dataset(p)


def test_identification_and_causality(tmp_path):
    p = tmp_path / "data"
    make_dataset(p)
    r = identify(p, p / "fit")
    assert r["accepted"] and r["test"]["candidate"]["p95_deg"] < 0.01
    m = load(p / "fit/candidate.json")
    cfg, g = dataset(p)
    _, t, u, q = g["test"][0]
    y = predict(m, u, t, cfg["settings"])
    u[15:] += 1
    assert np.array_equal(predict(m, u, t, cfg["settings"])[:15], y[:15])
    with pytest.raises(ValueError, match="profile"):
        predict(m, u, t, dict(cfg["settings"], hz=25))


def test_code_edit_is_bounded():
    with pytest.raises(ValueError):
        source([("custom", 1)])
    with pytest.raises(ValueError):
        source([("lead", np.inf)])
    policy = compile_policy([("lead", 1.0), ("start", 0.25)])
    target = np.arange(12.0).reshape(6, 2)
    assert np.max(abs(policy(target) - target)) <= np.deg2rad(1.0) + 1e-10
    assert np.array_equal(policy(target)[:3], policy(target[:3]))


def test_single_regression_blocks_release():
    a = dict(mean_deg=1, p95_deg=2, max_deg=3, cases={"t": {"p95_deg": 2}})
    assert not better(a, dict(a, mean_deg=0.9, p95_deg=1.8, cases={"t": {"p95_deg": 2.1}}))


def test_decision_recomputes_trajectories(tmp_path):
    p = tmp_path / "data"
    make_dataset(p)
    response = p / "fit"
    identify(p, response)
    agent = p / "agent"
    evolve(p, response, agent, rounds=1)
    inputs = p / "inputs"
    servo.identify(p, p / "servo")
    prepare(p, agent, inputs, p / "servo")
    phys = p / "phys"
    phys.mkdir()
    bundle = Path(__file__).resolve().parents[1] / "examples/fixture/bundle"
    trial = np.load(inputs / "3.npz")
    for label in ("baseline", "candidate"):
        ref = trial["reference"]
        np.savez(
            phys / (label + "_3.npz"),
            reference=ref,
            actual=ref + (0 if label == "baseline" else 0.1),
            command=trial[label],
        )
    dump(
        phys / "result.json",
        dict(
            passed=True,
            episodes={"3.npz": {}},
            solver="test",
            absent=[],
            job_sha256=sha(bundle / "job.json"),
            inputs_sha256=sha(inputs / "audit.json"),
            candidate_sha256=sha(agent / "candidate.py"),
        ),
    )
    result = decide(bundle, agent, inputs, phys, p / "final.json", p)
    assert not result["physx_passed"] and result["selected"] == "baseline.py"
    (agent / "candidate.py").write_text("changed")
    with pytest.raises(ValueError, match="candidate"):
        decide(bundle, agent, inputs, phys, p / "next.json", p)


@pytest.mark.parametrize("backend", ["openai", "anthropic", "ollama"])
def test_proposals_through_http_and_search(tmp_path, monkeypatch, backend):
    import io
    import json
    import urllib.request

    calls = []
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "fake-key")
    model = "sample-model"
    text = json.dumps({"expressions": ["0.4*d", "d + 1", "__import__('os')"]})

    def fake_open(self, req, timeout):
        payload = json.loads(req.data)
        calls.append(payload)
        assert timeout > 0 and payload["model"] == model
        headers = {k.lower(): v for k, v in req.header_items()}
        if backend == "openai":
            assert req.full_url == "https://api.openai.com/v1/responses"
            assert headers["authorization"] == "Bearer fake-key" and "x-api-key" not in headers
            assert payload["store"] is False and payload["text"]["format"]["strict"]
            prompt = payload["input"]
            reply = dict(status="completed", output=[
                dict(type="reasoning"), dict(type="message", content=[dict(type="output_text", text=text)])
            ])
        elif backend == "anthropic":
            assert req.full_url == "https://api.anthropic.com/v1/messages"
            assert headers["x-api-key"] == "fake-key" and "authorization" not in headers
            assert payload["output_config"]["format"]["type"] == "json_schema"
            prompt = payload["messages"][0]["content"]
            reply = dict(stop_reason="end_turn", content=[dict(type="text", text=text)])
        else:
            assert req.full_url.startswith("http://127.0.0.1:")
            assert "fake-key" not in str(headers)
            prompt = payload["prompt"]
            reply = dict(response=text)
        fb = json.loads(prompt.splitlines()[-1])
        assert set(fb["best_fit"]) == {"mean_deg", "p95_deg", "max_deg"}
        if len(calls) == 2 and backend != "ollama":
            assert [row["expr"] for row in fb["past"]] == ["0.4*d"]
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    p = tmp_path / "data"
    make_dataset(p)
    identify(p, p / "fit")
    out = tmp_path / "agent"
    result = evolve(p, p / "fit", out, rounds=2, provider=backend, model_id=model)
    assert len(calls) == 2 and result["provider"] == backend
    assert result["generator"] == (model if backend == "ollama" else backend + "/" + model)
    assert len(load(out / "round_0.json")) == 1
    assert sum("rejected" in row for row in result["model_feedback"]) == 2
    assert result["physical_authorization"] is False
    for file in out.iterdir():
        assert "fake-key" not in file.read_text()


@pytest.mark.parametrize("provider,reply", [
    ("openai", {"status": "incomplete"}),
    ("openai", {"status": "completed", "output": [{"type": "message", "content": [{"type":"refusal"}]}]}),
    ("anthropic", {"stop_reason": "max_tokens"}),
    ("anthropic", {"stop_reason": "end_turn", "content": [{"type": "text", "text": "{}"}]}),
])
def test_reject_incomplete_proposals(monkeypatch, tmp_path, provider, reply):
    from twinrsi import providers, coder

    monkeypatch.setenv(providers.KEYS[provider], "fake")
    monkeypatch.setattr(providers, "_post", lambda *a: reply)
    with pytest.raises(ValueError):
        coder.propose("m", 0, dict(mean_deg=1, max_deg=2, p95_deg=1), [], tmp_path, provider=provider)


def test_cloud_preflight_before_gpu(tmp_path, monkeypatch):
    from twinrsi import workflow, providers

    spec = tmp_path / "spec.json"
    out = tmp_path / "out"
    for provider, key in providers.KEYS.items():
        monkeypatch.delenv(key, raising=False)
        dump(spec, {"provider": provider, "model": "m"})
        with pytest.raises(ValueError, match=key):
            workflow.run(spec, out, fresh=True)
        with pytest.raises(ValueError, match="requires --fresh"):
            workflow.run(spec, out, override=(provider, "m"))
        assert not out.exists()
        assert providers.check(provider, "m", live=False) == provider + "/m"
