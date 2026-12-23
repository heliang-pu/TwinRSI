"""Rigid SI scene authoring. world_from_cv maps OpenCV column vectors to Z-up world."""

import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdLux, UsdPhysics, Gf, Vt
from .common import require


def rigid(matrix):
    m = np.asarray(matrix, dtype=float)
    require(
        m.shape == (4, 4) and np.isfinite(m).all() and np.allclose(m[3], [0, 0, 0, 1]),
        "expected finite homogeneous transform",
    )
    r = m[:3, :3]
    require(
        np.allclose(r.T @ r, np.eye(3), atol=1e-6) and np.isclose(np.linalg.det(r), 1),
        "pose must be a rotation without scale or reflection",
    )
    return m


def register(record):
    """Each correspondence is [x,y,z, X,Y,Z] in local / world metres."""

    def pairs(name, minimum):
        data = np.array(record[name], float)
        require(
            data.ndim == 2
            and len(data) >= minimum
            and data.shape[1] == 6
            and np.isfinite(data).all(),
            name + " correspondences",
        )
        return data[:, :3], data[:, 3:]

    a, b = pairs("fit", 3)
    u, v = pairs("check", 1)
    require(
        not np.any(np.all(np.isclose(a[:, None, :], u[None, :, :], atol=1e-9), axis=2)),
        "hold out different landmarks",
    )
    x = a - a.mean(0)
    y = b - b.mean(0)
    U, s, Vt_ = np.linalg.svd(x.T @ y)
    require(s[1] > max(s[0] * 1e-6, 1e-14), "collinear or degenerate landmarks")
    r = Vt_.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt_.T @ U.T))]) @ U.T
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = b.mean(0) - r @ a.mean(0)
    errors = {}
    for key, p, q in [("fit", a, b), ("check", u, v)]:
        d = np.linalg.norm(p @ r.T + m[:3, 3] - q, axis=1) * 1000
        errors[key] = {
            "n": len(p),
            "rms_mm": float(np.sqrt(np.mean(d**2))),
            "max_mm": float(d.max()),
            "worst": int(d.argmax()),
        }
        require(d.max() <= record["max_mm"], f"{key} registration error {d.max():.3f} mm")
    return rigid(m), errors


def place(obj, matrix):
    m = rigid(matrix)
    obj.AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))


def camera(st, v):
    cam = UsdGeom.Camera.Define(st, v["path"])
    t = rigid(v["world_from_cv"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
    place(cam, t)
    w, h = v["size"]
    fx, fy, cx, cy = v["intrinsics"]
    require(
        min(fx, fy) > 0 and 0 <= cx < w and 0 <= cy < h and np.isfinite([fx, fy, cx, cy]).all(),
        "bad K",
    )
    f = 2.0
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(w * f / fx)
    cam.CreateVerticalApertureAttr(h * f / fy)
    cam.CreateHorizontalApertureOffsetAttr((w / 2 - cx) * f / fx)
    cam.CreateVerticalApertureOffsetAttr((cy - h / 2) * f / fy)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 100))


def make_object(st, name, obj, d):
    from pxr import Sdf

    require(Sdf.Path.IsValidIdentifier(name), "invalid prim name")
    root = "/World/TwinRSI/" + name
    require(not st.GetPrimAtPath(root), "duplicate object")
    X = UsdGeom.Xform.Define(st, root)
    require(not ("registration" in obj and "pose" in obj), "choose pose or point pairs")
    diag = {}
    if "registration" in obj:
        pose, diag = register(obj["registration"])
    else:
        pose = obj.get("pose", np.eye(4))
    place(X, pose)
    path = root + "/Shape"
    kind = obj["kind"]
    if kind == "box":
        geom = UsdGeom.Cube.Define(st, path)
        geom.CreateSizeAttr(1.0)
        size = obj["size_m"]
        require(len(size) == 3 and min(size) > 0 and np.isfinite(size).all(), "bad dimensions")
        geom.AddScaleOp().Set(Gf.Vec3f(*size))
    elif kind == "cylinder":
        require(min(obj["radius_m"], obj["height_m"]) > 0, "bad cylinder")
        geom = UsdGeom.Cylinder.Define(st, path)
        geom.CreateRadiusAttr(obj["radius_m"])
        geom.CreateHeightAttr(obj["height_m"])
    elif kind == "mesh":
        import trimesh

        f = d / "assets" / obj["file"]
        require(
            f.resolve().is_relative_to((d / "assets").resolve())
            and f.suffix.lower() in (".stl", ".obj", ".ply"),
            "expected local CAD mesh",
        )
        m = trimesh.load(f, force="mesh", skip_materials=True)
        xyz = np.asarray(m.vertices) * {"mm": 0.001, "m": 1}[obj["unit"]]
        require(len(m.faces) > 0 and np.isfinite(xyz).all(), "empty CAD")
        geom = UsdGeom.Mesh.Define(st, path)
        pts = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz, dtype=np.float32))
        geom.CreatePointsAttr(pts)
        geom.CreateFaceVertexCountsAttr([3] * len(m.faces))
        geom.CreateFaceVertexIndicesAttr(m.faces.ravel().tolist())
        geom.CreateSubdivisionSchemeAttr("none")
        geom.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
        diag.update(triangles=len(m.faces), extent_mm=(np.ptp(xyz, axis=0) * 1000).tolist())
    else:
        raise ValueError(f"Unknown shape {kind}")
    prim = geom.GetPrim()
    if obj.get("collision", True):
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        if kind == "mesh":
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    mat = UsdShade.Material.Define(st, root + "/Material")
    shader = UsdShade.Shader.Define(st, root + "/Material/PBR")
    shader.CreateIdAttr("UsdPreviewSurface")
    color = obj["color"]
    require(len(color) == 3 and all(0 <= c <= 1 for c in color), "linear RGB expected")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    for k, x in [("roughness", 0.55), ("metallic", 0.0)]:
        value = obj.get(k, x)
        require(0 <= value <= 1, k)
        shader.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(value))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    return dict(world_from_object=np.asarray(pose).tolist(), **diag)


def populate(st, cfg, d):
    diag = {name: make_object(st, name, obj, d) for name, obj in cfg.get("objects", {}).items()}
    for key, item in cfg.get("lights", {}).items():
        path = "/World/Lights/" + key
        require(not st.GetPrimAtPath(path), "existing light")
        if item["kind"] == "dome":
            lamp = UsdLux.DomeLight.Define(st, path)
        elif item["kind"] == "rect":
            lamp = UsdLux.RectLight.Define(st, path)
            w, h = item["size_m"]
            lamp.CreateWidthAttr(w)
            lamp.CreateHeightAttr(h)
            place(lamp, item["pose"])
        else:
            raise ValueError("unknown light type")
        lamp.CreateIntensityAttr(item["intensity"])
        lamp.CreateColorAttr(Gf.Vec3f(*item["color"]))
    for v in cfg["views"].values():
        existing = st.GetPrimAtPath(v["path"])
        if not existing:
            camera(st, v)
        else:
            require(
                "world_from_cv" not in v and "intrinsics" not in v,
                "cannot alter an existing camera",
            )
    return diag


def projection_check(stage, view):
    """Compare independent world landmarks to their undistorted image coordinates."""
    cam = UsdGeom.Camera.Get(stage, view["path"]).GetCamera(0)
    require(cam.projection == Gf.Camera.Perspective, "perspective camera required")
    frustum = cam.frustum
    proj = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
    w, h = view["size"]
    points = np.asarray(view["check_pixels"], dtype=float)
    require(
        points.ndim == 2
        and points.shape[1] == 5
        and len(points) >= 1
        and np.isfinite(points).all(),
        "expected X,Y,Z,u,v",
    )
    records = []
    for X, Y, Z, u, v in points:
        require(0 <= u < w and 0 <= v < h, "observation outside sensor")
        pixel = proj.Transform(Gf.Vec3d(X, Y, Z))
        require(max(map(abs, pixel)) <= 1, "landmark outside camera frustum")
        x, y = (1 + pixel[0]) * w / 2, (1 - pixel[1]) * h / 2
        d = float(np.hypot(x - u, y - v))
        records.append(dict(expected_px=[u, v], projected_px=[x, y], error_px=d))
    err = np.array([r["error_px"] for r in records])
    require(err.max() <= view["max_px"], f'{view["path"]} reprojection error {err.max():.3f} px')
    return dict(
        n=len(records),
        points=records,
        rms_px=float(np.sqrt(np.mean(err**2))),
        max_px=float(err.max()),
    )
