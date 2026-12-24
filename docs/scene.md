# 工位场景：装配、渲染、调灯光、导出

这一半回答“孪生看起来像不像”：把 CAD、实测点和照片装成一个 USD 工位，在 Isaac Sim 里渲染，再用没参与调整的照片复核。机器人动起来像不像，见[标定](calibration.md)和[杯子任务](task.md)。

**第一次使用**，建议先运行自带的夹具台样例。它包含两组独立渲染的合成参考和 10 张候选，复算分数无需 GPU。接入自己的场景见[新工位指南](new-station.md)。

| 合成验证图 | 初始 USD | 选中的灯光和曝光 |
|---|---|---|
| ![验证](../examples/fixture/references/check.png) | ![初始](../examples/fixture/frames/base/inspection/02.png) | ![选择](../examples/fixture/frames/soft/inspection/01.png) |

## 跑一遍自带的夹具台

4090 上的 `~/workspace/TwinRSI` 已配好 Python 3.11。每一轮结果放一个新目录。

```bash
cd ~/workspace/TwinRSI
mkdir -p runs
cp -r examples/fixture runs/first
./twin verify runs/first
./twin tune runs/first
./twin export runs/first runs/first/replay
```

打开 `runs/first/decision/report.html`，拖动滑块比较验证图和渲染图。切换右侧下拉框可对比基线和候选。图文版在同目录的 `report.md`，连同 `evidence/` 一起复制。HTML 可以单独拷走，内含参考图。

在新机器上从仓库根目录安装。渲染单独用 Isaac Sim 5.1 的 Python，避免两套 USD 库冲突。

```bash
uv venv --python 3.11
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

## 场景怎么一轮轮改

```mermaid
flowchart LR
    A[实测点与 CAD] --> B[装配并检查尺度和投影]
    B --> C[Isaac 多视角渲染]
    C --> D[拟合照选灯光并逐轮细化 EV]
    D --> E[冻结方案并用独立照片复核]
    E -->|单路退化| F[保留基线]
    E -->|通过| G[采用候选]
    G --> H[独立复渲染]
    F --> H
    H --> I[外部任务实验]
    I --> J[相同输入配对复算]
    J -->|场景偏差| A
    J -->|策略偏差| I
```

1. **场景循环**支持米制 Z 向上 USD、毫米或米制 CAD、静态碰撞体、PBR 材质、灯光和固定相机。给出局部点和实测世界点后，用刚体配准求位姿，用留出的点核查装配误差。还可以指定独立像素点检查相机投影。
2. **改进循环**在指定范围内选全场景共享的灯光，每路相机独立细化曝光。每轮以当前最优值为中心，评估相邻步长。拟合结果写成 `proposal.json` 后才用验证图评分。各相机平均 MAE 须有正改善且达到阈值，任一相机退化都会回退。任务层提供配对比较工具，实验由外部程序运行。

颜色拟合只修改灯强和曝光。几何配准、关节响应辨识和策略改写独立运行。VGGT 点云用于检查场景，真实物性和接触模型仍需单独测量。

## 两次实测结果

本次使用 PRO 6000 上的 Isaac Sim 5.1、RTX PathTracing、24 SPP。RGB MAE 是评分区域内 0–255 通道值的平均绝对差，越低越好。它和三维毫米误差、投影像素误差分别报告。

| 数据来源 | 观察范围 | 原始 MAE | 候选 MAE | 最终配置 |
|---|---|---:|---:|---|
| 夹具台合成参考 | inspection 全图 | 13.57 | 2.75 | soft，−0.2 EV |
| PiPER 第二次实拍 | 最高顶摄咖啡机区域 | 15.70 | 16.36 | 保留原版 |
| PiPER 第二次实拍 | 第二顶摄咖啡机区域 | 17.99 | 17.72 | 保留原版 |

夹具台的两张参考由 `init --target` 创建的另一组灯光生成，灯光强度与拟合候选不同。该例只检验软件流程。PiPER 方案在拟合照片上的双路均值从 16.59 降到 15.42，但换一批照片后最高顶摄退化，两路一起回退。实拍来自既有记录，左侧木板和备用杯已移动，评分只覆盖咖啡机局部。这批照片用于开发，后续比较请换一批未参与调参的验证图。

导出的场景在独立 Isaac 进程重渲染，夹具台和两路顶摄与原选中帧的区域 MAE 分别为 0、0.092、0.067。这个指标只反映渲染重复性。PiPER 相机初始化有光圈比例提示，程序恢复原镜头属性并检查位姿。仍需用实拍点验证传感器映射。

## 怎么接入下一台设备

```bash
./twin init runs/station01
# 编辑 runs/station01/project.json，替换 assets 内的几何和 references 内的实拍
./twin build runs/station01
# ISAAC_PYTHON 指向已配置 Isaac Sim 5.1 的 Python 可执行文件
"$ISAAC_PYTHON" -m twinrsi.isaac runs/station01/bundle runs/station01/frames --spp 24
./twin verify runs/station01
./twin tune runs/station01
./twin export runs/station01 runs/station01/replay
"$ISAAC_PYTHON" -m twinrsi.isaac runs/station01/replay runs/station01/replay/frames --spp 24
./twin recheck runs/station01 runs/station01/replay
```

在另一台 GPU 主机运行时，只需传 `twinrsi/`、`bundle/` 或 `replay/`，原始参考照留在本地。渲染完成后取回对应的 `frames/`，检查终端有 `TWINRSI_DONE` 及完整的 `render.json`。适用已有 Isaac 环境或通过 GPU 调度器运行。不要把普通虚拟环境的 site-packages 注入 Isaac。

## 复用已有 PiPER 工位

```bash
./twin piper runs/magnifica01 --bench ../piper-bench-twin --captures ../tablet_tap/runs
./twin build runs/magnifica01
```

这个适配器检查原项目发布记录，再拷贝 Magnifica 场景、纹理和两路固定相机 `scene_042737`、`scene_043723` 的照片。之后按上面步骤渲染。其他项目可以直接用 `init`，不需要 PiPER 项目。这里没有采集相机、操作 CAN 或向机械臂发指令的入口。

## 比较同一起点的策略或机构版本

```bash
.venv/bin/twinrsi-paired examples/matched/route01.csv examples/matched/mount02.csv --goal lower
```

工具沿用了 PiPER 项目 Real2Sim 的 `paired.py`。两个 CSV 来自旧 Ø8.5 mm 笔的历史对照。40 个案例里通过数从 21 到 24，两版均有 16 个拒绝。多项指标来自同一组试验，不能累加试验数。当前 Ø12 mm 笔需要自己的实验数据。

每行填写 `split,case,seed,input_sha256,outcome,metric,unit,value`。输入哈希包含本例初始条件，两个版本共用。用 `pass`、`failed`、`refused` 保留全部结局，只有双方通过的样本计算连续指标变化。方向不同的指标请分开运行。每次更改控制策略后，外部实验仍需验证完整任务。
