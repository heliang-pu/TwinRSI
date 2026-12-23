"""Portable reports with the original, unmodified evidence files."""

import base64
from html import escape
import shutil
from .common import load

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#101924;color:#ecf4f7;font:16px/1.6 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:36px 4vw}header,section{margin-bottom:26px}
small,code{font:14px monospace;letter-spacing:.06em;color:#79dbcc}h1{font-size:clamp(26px,4vw,44px);line-height:1.2}
section{background:#1a2938;border:1px solid #304152;border-radius:15px;padding:20px}
h2{margin:0 0 10px}p,footer{color:#bacddc}strong{color:#ffcd83}
.compare{position:relative;overflow:hidden;border-radius:7px;--cut:50%}
img{width:100%;display:block}.compare img+img{position:absolute;inset:0;clip-path:inset(0 0 0 var(--cut))}
.compare i{position:absolute;left:var(--cut);top:0;height:100%;border-left:2px solid white}
b{position:absolute;border:2px dashed #49f4d2;pointer-events:none}
input{display:block;width:100%;accent-color:#66daca;margin:14px 0}
select{background:#11202f;border:1px solid #66daca;color:#eafffb;border-radius:6px;padding:7px}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:24px}.flex{display:flex;justify-content:space-between;align-items:center}
table{border-collapse:collapse;text-align:left;width:100%}td,th{padding:9px 4px;border-bottom:1px solid #394959}
@media(max-width:760px){.grid{display:block}section{padding:12px}}
"""
SCRIPT = """
document.querySelectorAll("section").forEach(s=>{
const slider=s.querySelector('input'), sel=s.querySelector('select'), pic=s.querySelector('.compare');
slider.oninput=()=>pic.style.setProperty('--cut',slider.value+'%');
sel.onchange=()=>{const img=pic.querySelector('img+img');img.src=img.dataset[sel.value];img.alt=sel.selectedOptions[0].text};
});
"""


def render(root, out, cfg, result):
    proposal = load(out / "proposal.json")
    job = load(root / "bundle/job.json")
    meta = load(root / "frames/render.json")
    archive = load(root / "import.json") if (root / "import.json").is_file() else {}
    kind = (
        "合成对照 · 两次 Isaac 渲染"
        if archive.get("reference_kind") == "synthetic"
        else ("历史实拍 · 咖啡机局部" if archive.get("source_scene") else "用户提供的参考图")
    )
    label = "采用候选" if result["accepted"] else "保留基线"
    choice = result["variant"]
    options = proposal["options"]
    start = sum(
        x["rounds"][0]["probes"][0]["mae"] for x in options["base"]["views"].values()
    ) / len(cfg["views"])
    title = cfg["name"]
    subtitle = f"{kind} · {meta['engine']} · RTX PathTracing · {meta['spp']} SPP · {len(meta['images'])} 张候选图"
    intro = f"拟合集平均 MAE 从 {start:.2f} 到 {options[choice]['mean_mae']:.2f}。验证集平均改善 {result['mean_gain']:+.2f}，要求改善至少 {cfg['min_gain']:.2f} 且各相机均无退化。"
    why = (
        "，".join(
            "平均改善未达标" if r == "insufficient_mean_gain" else r.split(":")[0] + " 验证误差升高"
            for r in result["reasons"]
        )
        or "通过本次视觉验证"
    )
    html = [
        f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TwinRSI · {escape(title)}</title>
<style>{STYLE}</style><main><header><small>TWINRSI &nbsp; / &nbsp; SCENE REVIEW</small><h1>{escape(title)} · {label}</h1><p>{escape(subtitle)}</p>
<strong>{choice}　{why}</strong><p>{intro}</p></header>"""
    ]
    md = [f"# TwinRSI · {title}", subtitle, f"## {label} · {choice}", why, intro]
    assets = out / "evidence"
    assets.mkdir()
    for name, row in result["views"].items():
        v = cfg["views"][name]
        w, h = v["size"]
        x, y, r, b = v.get("roi", [0, 0, w, h])
        sources = {
            "fit": root / v["fit"],
            "check": root / v["check"],
            "base": root / "frames" / row["base_file"],
            "candidate": root / "frames" / row["candidate_file"],
        }
        links = {}
        for k, p in sources.items():
            rel = f"evidence/{name}-{k}{p.suffix.lower()}"
            shutil.copyfile(p, out / rel)
            links[k] = rel

        def data(k):
            p = out / links[k]
            fmt = "jpeg" if p.suffix in (".jpg", ".jpeg") else "png"
            return "data:image/" + fmt + ";base64," + base64.b64encode(p.read_bytes()).decode()

        table = ""
        desc = f"ROI [{x}, {y}, {r}, {b}] · 候选 {row['ev']:+.2f} EV"
        md.extend(
            [
                f"## {name}",
                desc,
                f"拟合参考与验证参考分别来自 `{v['fit']}` 和 `{v['check']}`。",
                f"| 验证参考 | Isaac 基线 | Isaac 候选 |\n|---|---|---|\n| ![参考]({links['check']}) | ![基线]({links['base']}) | ![候选]({links['candidate']}) |",
                "| 验证区指标 | 基线 | 候选 |\n|---|---:|---:|",
            ]
        )
        for metric, key in [("RGB MAE", "mae"), ("RGB P95", "p95"), ("亮度梯度误差", "gradient")]:
            a = row["baseline"][key]
            z = row["candidate"][key]
            table += f"<tr><td>{metric}</td><td>{a:.2f}</td><td>{z:.2f}</td></tr>"
            md[-1] += f"\n| {metric} | {a:.2f} | {z:.2f} |"
        trace = " → ".join(f"{s['chosen']:+.2f}" for s in options[choice]["views"][name]["rounds"])
        md.append(f"用[拟合图]({links['fit']})逐轮选择曝光量，结果为 {trace} EV。")
        cand = data("candidate")
        html.append(f"""<section><h2>{name}</h2><div class="grid"><div>
<div class="compare"><img alt="验证参考" src="{data('check')}"><img alt="候选" src="{cand}" data-candidate="{cand}" data-base="{data('base')}"><i></i>
<b style="left:{100*x/w}%;top:{100*y/h}%;width:{100*(r-x)/w}%;height:{100*(b-y)/h}%"></b></div>
<input aria-label="{name} 对比位置" type="range" value="50" min="0" max="100"><div class="flex">左侧 · 验证参考<label>右侧　<select aria-label="{name} 渲染方案"><option value="candidate">Isaac 候选</option><option value="base">Isaac 基线</option></select></label></div></div>
<div><small>VALIDATION</small><table><tr><th>指标</th><th>基线</th><th>候选</th></tr>{table}</table><p>青色虚线标出评分区域。拖动滑块查看边缘、阴影和反光差异。</p>
<p>{desc}</p><p>拟合阶段逐轮选择的 EV<br>{trace}</p></div></div></section>""")
    notes = [
        "RGB 采用 0–255 通道值，三个指标均越低越好。只有 MAE 参与筛选。颜色误差无法换算成毫米，也无法判断碰撞或接触力。"
    ]
    if archive.get("source_scene"):
        notes.append(
            "两次实拍左侧的木板和备用杯位置不同。评分区域聚焦咖啡机，未覆盖整桌或腕部。下一轮可固定杯位，分开检查金属反光与桌布阴影。"
        )
    for k, diag in job.get("projection", {}).items():
        notes.append(
            f"{k} 有 {diag['n']} 个投影检查点，RMS {diag['rms_px']:.3f} px，最大残差 {diag['max_px']:.3f} px。"
        )
    for k, diag in job["geometry"].items():
        if "check" in diag:
            notes.append(
                f"{k} 使用 {diag['fit']['n']} 个拟合点和 {diag['check']['n']} 个检查点。最大检查残差 {diag['check']['max_mm']:.4f} mm，仅适用于提供的坐标。"
            )
    notes.append("最终配置见 profile.json 和 scene.usda。仅供离线仿真。")
    md += ["## 结果范围", *notes]
    html += [
        "<footer>"
        + "".join("<p>" + escape(n) + "</p>" for n in notes)
        + "</footer></main><script>"
        + SCRIPT
        + "</script></html>"
    ]
    (out / "report.html").write_text("\n".join(html), encoding="utf8")
    (out / "report.md").write_text("\n\n".join(md) + "\n", encoding="utf8")
