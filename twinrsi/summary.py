"""Self-contained experiment review for the dual-loop workflow."""

import base64
from html import escape
from .common import load


def page(out, root, frames, result):
    cfg = load(root / "project.json")
    zero = cfg["exposures"].index(0)

    def png(p):
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()

    r = result
    s = r["strategy"]["metrics"]
    contact = r["contact"]
    physical = contact["parameters"]
    model = r["response"]["test"]
    view = r["appearance"]
    lab = r["stability"]
    trust = r["strategy"]["replay_trust"]
    policy = {"accepted": "候选策略通过仿真复核", "rejected": "候选未通过，保留原策略",
              "inconclusive": "回放不可信，本次不能判断策略"}[r["strategy"]["verdict"]]  # fmt: skip
    scene = "保留原场景" if r["station_selected"] == "existing" else "采用候选场景"
    body = [
        f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>TwinRSI · 实验复核</title>
<style>
*{{box-sizing:border-box}}body{{background:#0b1420;color:#e6eff8;font:16px/1.65 system-ui;margin:0}}
main{{max-width:1140px;margin:auto;padding:32px 4%}}h1{{font-size:clamp(22px,4vw,40px)}}h2{{margin-top:0}}
small{{letter-spacing:2px;color:#67dac9}}section{{padding:22px;background:#162638;border:1px solid #354453;margin:24px 0;border-radius:16px}}
strong{{color:#ffcd83}}p{{color:#b4cad6}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
img{{display:block;width:100%;border-radius:5px}}figure{{margin:0}}figcaption{{margin:9px 0}}table{{width:100%;text-align:left;border-collapse:collapse}}
td,th{{padding:7px;border-bottom:1px solid #43566d}}@media(max-width:680px){{.grid{{display:block}}section{{padding:14px}}}}
</style><main><small>TWINRSI / 0.4　·　OFFLINE REVIEW</small>
<h1>{scene}　·　{policy}</h1>
<p>仅供仿真复核。{'复算已有 Isaac 记录' if r['mode']=='archive' else '新一轮 Isaac 实验'}。图像分数只比较项目指定区域，MAE 按 0–255 通道值计算，越低越好。</p>"""
    ]
    for k, row in view["views"].items():
        v = cfg["views"][k]
        body.append(f"<section><h2>{escape(k)}</h2><div class=grid>")
        for caption, path in [
            ("实拍验证图", root / v["check"]),
            (
                f"原版 · MAE {row['baseline']['mae']:.3f}",
                root / "frames/base" / k / f"{zero:02d}.png",
            ),
            (f"新刚体 · MAE {row['candidate']['mae']:.3f}", frames / "base" / k / "00.png"),
        ]:
            body.append(
                f'<figure><img alt="{caption}" src="{png(path)}"><figcaption>{caption}</figcaption></figure>'
            )
        body.append("</div></section>")
    body.append(f"""<section><h2>开口杯与接触验证</h2>
<strong>原托盘落球验证{'通过' if lab['passed'] else '未通过'}</strong>
<p>仿真频率 {lab['hz']} Hz，共 {lab['steps']} 步。球心停在杯底坐标原点上方 {lab['probe_height_mm']:.2f} mm。落球只检查开口与承托，不验证抓取。</p>
<p>以下为独立仿真试件。{contact['total']} 条记录中，{contact['fit_trials']} 条拟合，{contact['check_trials']} 条复核，{len(contact['refused'])} 条无法估计。质量 {physical['mass_kg']*1000:.2f} g，动摩擦系数 {physical['mu_dynamic']:.4f}，恢复系数 {physical['restitution']:.4f}。这些数值不代表真杯。</p></section>
<section><h2>关节辨识与策略验证</h2>
<p>策略生成器　{escape(r["generator"])}</p>
<p>{model['candidate']['frames']} 帧历史观测的关节预测 P95 从 {model['baseline']['p95_deg']:.3f}° 降到 {model['candidate']['p95_deg']:.3f}°。</p>
<p><strong>先看回放可不可信</strong>：原策略在 {escape(r["strategy"]["replay"])} 里重放，和真机编码器相差 P95 {trust['replay']['p95_deg']:.3f}°；直接假设“手臂等于指令”相差 {trust['command']['p95_deg']:.3f}°。{'每段日志都比后者准，可以用来比较策略。' if trust['trusted'] else '没有做到每段都比后者准，不能用来比较策略。'}</p>
<p>下表是同一回放里两版策略相对参考轨迹的跟踪误差。</p>
<table><tr><th>轨迹</th><th>原版 P95</th><th>候选 P95</th></tr>""")
    for name, a in s["baseline"]["cases"].items():
        body.append(
            f"<tr><td>{escape(name)}</td><td>{a['p95_deg']:.3f}°</td><td>{s['candidate']['cases'][name]['p95_deg']:.3f}°</td></tr>"
        )
    for name, key in [("合计 P95", "p95_deg"), ("均值", "mean_deg"), ("最大", "max_deg")]:
        body.append(
            f"<tr><th>{name}</th><td>{s['baseline'][key]:.3f}°</td><td>{s['candidate'][key]:.3f}°</td></tr>"
        )
    body.append(
        "</table><p>要求均值和总体 P95 都下降，同时逐段检查 P95 与最大值。保留原版只表示候选未通过，真实执行仍需独立验证。</p></section></main></html>"
    )
    (out / "review.html").write_text("".join(body), encoding="utf8")
