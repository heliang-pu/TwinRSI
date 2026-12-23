"""A self-contained millimetre CAD fixture and zenith inspection camera."""

from .common import dump


def translate(x, y, z):
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def init(root, target=False):
    root.mkdir(parents=True, exist_ok=False)
    (root / "assets").mkdir()
    (root / "references").mkdir()
    import trimesh

    trimesh.creation.cylinder(radius=45, height=58, sections=96).export(
        root / "assets" / "part.stl"
    )
    # A fixture block in millimetres. No geometry or labels from the PiPER workcell.
    stock = trimesh.creation.box([110, 64, 28])
    stock.export(root / "assets" / "fixture.stl")
    pose = translate(0, 0, 0.82)
    pose[1][1] = pose[2][2] = -1
    project = dict(
        schema=1,
        name="Fixture · 夹具台",
        objects={
            "table": dict(
                kind="box",
                size_m=[1.12, 0.84, 0.04],
                pose=translate(0, 0, -0.02),
                color=[0.34, 0.41, 0.43],
            ),
            "fixture": dict(
                kind="mesh",
                file="fixture.stl",
                unit="mm",
                metallic=0.54,
                roughness=0.34,
                color=[0.14, 0.29, 0.48],
                registration=dict(
                    fit=[
                        [0, 0, 0, 0.135, 0.025, 0.014],
                        [0.055, 0, 0, 0.135, 0.080, 0.014],
                        [0, 0.032, 0, 0.103, 0.025, 0.014],
                    ],
                    check=[[0.055, 0.032, 0.014, 0.103, 0.080, 0.028]],
                    max_mm=1,
                ),
            ),
            "pad": dict(
                kind="box",
                size_m=[0.21, 0.17, 0.016],
                pose=translate(-0.14, 0, 0.008),
                color=[0.07, 0.095, 0.12],
            ),
            "part": dict(
                kind="mesh",
                unit="mm",
                file="part.stl",
                pose=translate(-0.14, 0.018, 0.045),
                color=[0.86, 0.32, 0.063],
                metallic=0.24,
                roughness=0.25,
            ),
        },
        lights={
            "dome": dict(kind="dome", intensity=500, color=[0.88, 0.94, 1.0]),
            "softbox": dict(
                kind="rect",
                intensity=5200,
                color=[1.0, 0.88, 0.76],
                size_m=[0.45, 0.28],
                pose=translate(-0.36, -0.3, 0.57),
            ),
        },
        views={
            "inspection": dict(
                path="/World/Inspection",
                size=[800, 600],
                intrinsics=[840, 840, 400, 300],
                world_from_cv=pose,
                roi=[0, 0, 800, 600],
                fit="references/fit.png",
                check="references/check.png",
            )
        },
        variants={"base": {}, "soft": {"/World/Lights/softbox": 0.72}},
        exposures=[-0.4, -0.2, 0, 0.2, 0.4],
        steps=[0.4, 0.2],
        min_gain=0.25,
        notes="Synthetic landmarks exercise units and pose conventions. Supply two independent photographs before fitting.",
    )
    for i, (x, y) in enumerate(
        [(-0.224, 0.064), (-0.056, 0.064), (-0.224, -0.064), (-0.056, -0.064)]
    ):
        project["objects"][f"pin{i}"] = dict(
            kind="cylinder",
            height_m=0.006,
            radius_m=0.005,
            pose=translate(x, y, 0.019),
            color=[0.53, 0.54, 0.56],
            metallic=0.75,
            roughness=0.31,
        )
    if target:
        # Two synthetic lighting conditions off the search grid. No photographs.
        project["name"] = "Synthetic reference generator"
        project["lights"]["softbox"]["intensity"] *= 0.78
        project["lights"]["dome"]["intensity"] *= 0.81
        project.update(
            variants={
                "base": {},
                "check": {"/World/Lights/softbox": 1.045, "/World/Lights/dome": 1.02},
            },
            exposures=[0],
            steps=[],
        )
    dump(root / "project.json", project)
