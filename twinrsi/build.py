"""Freeze an Isaac input bundle. Camera references never enter this folder."""

import re
import shutil
import tempfile
from pathlib import Path
from .common import load, dump, require, verify, sha


def validate(cfg):
    require(cfg["schema"] == 1 and cfg["views"], "project schema/views")
    for key in [*cfg["views"], *cfg["variants"], *cfg.get("lights", {})]:
        require(re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", key), key)
    for v in cfg["views"].values():
        w, h = v["size"]
        require(
            all(type(x) == int and 16 <= x <= 8192 for x in (w, h))
            and v["path"].startswith("/World/"),
            "camera path/resolution",
        )
        x, y, r, b = v.get("roi", [0, 0, w, h])
        require(
            all(type(i) == int for i in (x, y, r, b))
            and 0 <= x <= r - 2
            and r <= w
            and 0 <= y <= b - 2
            and b <= h,
            "invalid ROI",
        )
        for k in ("fit", "check"):
            rel = Path(v[k])
            require(
                not rel.is_absolute()
                and ".." not in rel.parts
                and rel.parts[:1] == ("references",),
                "reference must be under references/",
            )
        require(v["fit"] != v["check"], "fit and check paths coincide")
    require(
        len({v["path"] for v in cfg["views"].values()}) == len(cfg["views"]),
        "duplicate camera path",
    )
    ev = cfg["exposures"]
    require(
        0 in ev and len(set(ev)) == len(ev) and all(-4 <= x <= 4 for x in ev),
        "invalid exposure bracket",
    )
    require(
        all(0 < s <= 4 for s in cfg["steps"]) and 0 <= cfg["min_gain"] <= 255,
        "invalid search parameters",
    )
    require(cfg["variants"]["base"] == {}, "base must be unchanged")
    for scales in cfg["variants"].values():
        require(all(0.01 <= v <= 100 for v in scales.values()), "light multiplier out of bounds")


def build(root, out):
    from pxr import Usd, UsdGeom, UsdLux

    root = root.resolve()
    cfg = load(root / "project.json")
    validate(cfg)
    if (root / "import.json").exists():
        verify(root, load(root / "import.json")["inputs"])
    require(not out.exists(), "choose a new bundle path")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        d = Path(tmp) / "data"
        d.mkdir()
        st = Usd.Stage.CreateNew(str(d / "scene.usda"))
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        assets = root / "assets"
        if assets.is_dir():
            require(
                not assets.is_symlink() and not any(p.is_symlink() for p in assets.rglob("*")),
                "bundle requires ordinary asset files",
            )
            shutil.copytree(assets, d / "assets")
        if cfg.get("base"):
            base = d / "assets" / cfg["base"]
            require(
                base.is_file() and base.resolve().is_relative_to((d / "assets").resolve()),
                "invalid base USD",
            )
            sub = Usd.Stage.Open(str(base))
            require(
                UsdGeom.GetStageUpAxis(sub) == "Z"
                and abs(UsdGeom.GetStageMetersPerUnit(sub) - 1) < 1e-7,
                "base must be in metres, Z up",
            )
            st.GetRootLayer().subLayerPaths = ["./assets/" + cfg["base"]]
            require(st.GetPrimAtPath("/World"), "missing /World in base")
        else:
            UsdGeom.Xform.Define(st, "/World")
        st.SetDefaultPrim(st.GetPrimAtPath("/World"))
        from .scene import populate, projection_check

        diagnostics = populate(st, cfg, d)
        for v in cfg["views"].values():
            require(UsdGeom.Camera.Get(st, v["path"]), "camera missing " + v["path"])
        for scales in cfg["variants"].values():
            for path in scales:
                p = st.GetPrimAtPath(path)
                require(
                    p
                    and p.HasAPI(UsdLux.LightAPI)
                    and p.GetAttribute("inputs:intensity").Get() is not None,
                    "light missing " + path,
                )
        st.GetRootLayer().Save()
        check_assets(d)
        files = {p.relative_to(d).as_posix(): sha(p) for p in sorted(d.rglob("*")) if p.is_file()}
        job = dict(
            schema=1,
            config_sha256=sha(root / "project.json"),
            views={k: dict(path=v["path"], size=v["size"]) for k, v in cfg["views"].items()},
            variants=cfg["variants"],
            exposures=cfg["exposures"],
            files=files,
            geometry=diagnostics,
        )
        checks = {
            key: projection_check(st, v) for key, v in cfg["views"].items() if "check_pixels" in v
        }
        if checks:
            job["projection"] = checks
        dump(d / "job.json", job)
        d.rename(out)
    return job


def check_assets(folder):
    # Inspect a copy of each layer. The deployed files must work after relocation.
    from pxr import Sdf, UsdUtils

    queue = [(folder / "scene.usda").resolve()]
    seen = set()
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        layer = Sdf.Layer.OpenAsAnonymous(str(path))
        refs = []

        def collect(value):
            refs.append(value)
            return value

        UsdUtils.ModifyAssetPaths(layer, collect)
        for ref in refs:
            if ref in ("OmniPBR.mdl", "OmniGlass.mdl"):
                continue
            target = (path.parent / ref).resolve()
            require(
                not Path(ref).is_absolute()
                and target.is_relative_to(folder.resolve())
                and target.is_file(),
                f"nonportable USD reference: {ref}",
            )
            if target.suffix.lower() in (".usd", ".usda", ".usdc"):
                queue.append(target)
