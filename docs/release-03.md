# TwinRSI 0.3.0　实验与复用指南

[![TwinRSI 0.3 架构图。Real2Sim 从多视角图像和 CAD 构建场景并用 Isaac Sim 校准。RSI 从历史日志辨识关节响应，生成候选策略并用 PhysX 对照验证。](images/twinrsi-architecture.png)](images/twinrsi-architecture.png)

这是 0.3 的结构，场景和策略两个循环各走各的。现在的闭环见 [README](../README.md)。

先打开 `review.html` 对比实拍、原版和新刚体的 Isaac 渲染，再打开 `point-cloud.html` 旋转查看双视角点云。这两份文件都可以离线使用。

## 已经验证了哪些结果

| 检查 | 结果 | 最终处理 |
|---|---|---|
| VGGT 原始点云 | 用两相机间距定尺度，估出托盘高 942.88 mm，工位杯座高 862.92 mm | 相差约 80 mm，不能直接用作碰撞面 |
| 轮廓和后挡板约束 | 原始圆柱方案杯底被抬高 1.66 mm。加入挡板平面后留出方向残差中位数 1.79 px，P95 为 5.43 px | 圆柱方案通过物理测试，两路 RGB MAE 升至 17.00 和 18.87，未选用 |
| 已有 CAD 与独立碰撞体 | 杯口 74 mm、底部 56 mm、高 85 mm。杯子有独立杯底和 32 个锥形侧壁碰撞块 | 原托盘 500 Hz、340 步的落球测试通过，球心稳定在杯底坐标上方 10 mm |
| CAD 视觉复核 | 两路区域 MAE 由 15.698、17.991 变为 15.694、17.989 | 平均改善约 0.003，低于原定 0.25，保留原场景 |
| Qwen 生成策略 | 只有第 1 轮给出可用的表达式，第 2、3 轮把反馈原样抄了回来。关节响应模型的留出跟踪 P95 从 1.227° 降至 0.297° | 只通过第一阶段 |
| 独立 Isaac PhysX 复核 | 5 段配对共 10 次。总体 P95 从 0.999° 降至 0.854°，但平均误差从 0.358° 升到 0.444° | 3 段 P95 退化，最大误差仍达 32.70°，退回原策略。0.4 查出仿真场景有错，改正后结论相反，见 [0.4 的结果记录](release-04.md) |

固定表达式搜索的旧轮次有 4 段 P95 退化，见 0.2 版记录。本轮 Qwen 策略有 3 段退化。

这些是离线开发数据。两路拍摄点参与定尺度，部分照片和历史轨迹也已在前几轮用过。轮廓保留方向来自同一组掩码，无法证明真实几何精度。未向机器人发指令。

## 在工作站复算

```bash
cd ~/workspace/TwinRSI
./twin run examples/bench-run.json runs/review_001
```

每次选择新输出目录。默认从已保存的分割和深度预测重新生成点云与 USD，检查图像、实验输入和仿真记录，重拟合关节响应，复算生成策略和 PhysX 的表现。历史相机配准只校验并引用先前结论。完整复算结果在 `review.html`、`result.json` 和 `decision.json`，分步进度在 `progress.json`。

## 在另一台电脑解包

`TwinRSI-0.3.0.zip` 是源码与可公开替换的示例。`TwinRSI-bench-data.tar.gz` 包含工位照片、资产、历史轨迹和 GPU 实验，按现场资料管理，勿公开上传。将两个文件放在同一目录，在新的空目录运行以下命令。

```bash
unzip TwinRSI-0.3.0.zip
cd TwinRSI
tar -xzf ../TwinRSI-bench-data.tar.gz
uv venv --python 3.11
uv pip install -e '.[test]' -c examples/replay-versions.txt
.venv/bin/python -m pytest -q
.venv/bin/twinrsi run examples/bench-run.json runs/recompute
```

本次复算环境为 Linux x86_64、Python 3.11。数值库或 USD 版本差异可能导致逐字节校验失败。Mac 可直接查看 HTML。实际验证使用本机 Linux 和远程 PRO 6000。

**在 Isaac 里看带新刚体的完整工位**，打开 `runs/package_cad/scene.usda`，保留同级 `source/` 和 `asset.usda`。这是独立候选，原工位文件保持不变。原托盘测试只保留咖啡机和杯体，独立策略跟踪使用原机械臂场景。未联合验证抓杯、放杯或出液。

## 新工位怎么接

1. 用 `docs/new-station.md` 生成米制工位、完成相机与参考照片配置，生成基线渲染。用 `docs/loops.md` 准备 SAM 2、VGGT、运动学和日志。原数字孪生无需改名或移动。
2. 从 SAM 2 的 vision.json 选托盘和杯子实例。复制 `examples/coffee-asset.json`，分别写入各视角的实例编号。不能把高顶摄编号直接照搬到低顶摄。当前几何拟合针对直立、圆口器皿和平面承托。需要对应的 USD 支撑点、托盘碰撞体和后挡板，其他器型需要增加几何适配。
3. 确认已有精确 CAD 时才启用 `examples/coffee-cad.json` 的 preserve_cad 选项。它检查 CAD 与图像拟合的一致性，然后保留 CAD 外观和原位姿。器壁厚度、杯底厚度、质量与接触参数为配置假设。程序不会从照片推断重量。
4. 复制 `examples/bench-run.json`，路径相对配置文件。新工作站需要重新做分割、深度、相机与日志准备。若没有原工位的相机证据，移除 camera_review。当前 PhysX 策略回放针对 PiPER 12 个关节，其他机械臂需适配关节名、增益和时间步。

## 重新运行 GPU 实验

```bash
# 在具备 Isaac Sim 5.1 环境和本地模型的 Linux 主机运行
export ISAAC_PYTHON=/path/to/isaac/python
./twin run examples/bench-run.json runs/new_experiment --fresh
```

`--fresh` 从准备好的 GPU 感知结果和基线渲染开始。它会重新构建物理资产、测试落球和接触实验、重渲染候选、拟合历史日志、搜索策略及执行 PhysX 对照。示例默认在本地 Ollama 请求 `qwen2.5vl:3b`，也可[选择 GPT 或 Claude](coding-agent.md)，删除配置的 model 字段可使用固定表达式搜索。既可用同机 Isaac 解释器，也可用项目中的 isaac-gq 适配器将三项 Isaac 工作发往已配置的 GPU 队列。

本工作站已配置远程 PRO 6000 队列。已验证一次完整的 `--fresh` 运行，队列任务 242、243、244 分别用于落球与接触实验、场景渲染和机械臂对照。自动生成的策略差异和归档版本相同。工作站结果见 `runs/all03/review.html`。使用新的输出目录，已有目录会被保留。

```bash
cd ~/workspace/TwinRSI
source .venv/pro6000.env
./twin run examples/bench-run.json runs/pro_iteration_01 --fresh
```

新机器使用 gq 时，手工设置 ISAAC_PYTHON 为项目根目录内 isaac-gq 的绝对路径，TWIN_HOST 为已有 SSH 别名，TWIN_REMOTE 为该项目独享的远端绝对目录，TWIN_ISAAC 为远端 Isaac 解释器绝对路径，TWIN_POOL 默认为 pro6000。凭据、主机配置和工作站本地环境不随代码包分发。适配器需要已有的 SSH 主机记录、rsync 和 gq，输入输出位于项目的 runs/ 下。它检查资产清单、传输仿真场景和测试指令，取回新结果。参考照片不在任务清单中。GPU 返回码之外还检查结果文件是否落盘。

模型只能使用当前和前一步参考增量、常数及有限的数学运算。每轮只提供拟合统计，程序验证语法树、静止输出与修正幅度，再生成可读 Python 和 diff。不会执行模型返回的任意脚本、修改机器人控制仓库或发布策略。模型文件需另备，压缩包不含权重。

## 如何录入真实物理实验

```bash
./twin contact examples/isaac-contact.json runs/contact_demo
```

样例为 PhysX 独立试件。14 段中用 8 段拟合、5 段复核，1 段没有可分辨的反弹，记录在 refused。135 g、动摩擦系数 0.32、恢复系数 0.55 的仿真试件反推为 134.99 g、0.3200、0.5522。逐渐加力时以 5 mm/s 定义的起滑比值约 0.389，与设置的静摩擦 0.48 有差别，程序不给出静摩擦点估计。这些数值不代表杯子，更不能用于现场补偿。

可用相同 JSON 格式录入实测，origin 设为 measured，填写 object_id、surface_id、instrument 和 gravity。各段使用唯一 id，split 为 fit 或 check，t_s 是单调递增的秒，v_m_s 是米每秒。分段对应同一物体和接触面。数据应来自已有同步测量。

- slide 为水平正向滑动，force_n 是沿速度方向的已知有符号恒力。至少三种独立力水平。质量由加速度对力的斜率确定，截距给出动摩擦。
- bounce 为一次独立的竖直撞击，速度向上为正。拟合时至少两次有可分辨回弹的碰撞。
- ramp 记录从零开始的力斜坡，rate_n_s 是 N/s，至少两条。每种试验均须留出复核段。
- 可选 static_trials 含至少两条独立的 id、normal_n、last_stick_n 和 first_slip_n，输出静摩擦区间。
- 可选 compression_trials 按 id 和 split 分组，含等长的 compression_m、compression_rate_m_s、normal_force_n 数组。拟合线性弹簧阻尼模型，留出段报告法向力误差。

目前没有真实物体的推力、回弹、法向力和压缩量记录。静摩擦区间、刚度和阻尼接口只通过了数值测试，未得到真机辨识值。
