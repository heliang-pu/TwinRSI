# TwinRSI 0.2　从两张实拍到策略复核

这次使用三类记录。咖啡机摆位取自两路固定顶摄同一时段的历史照片。手臂轮廓取自较早的双臂操作视频。关节辨识用对应的 10 Hz 历史操作记录。三组结果不能拼成一次真机咖啡任务的通过证明。

## 从哪看结果

| 入口（项目根目录下） | 观察结果 | 使用范围 |
|---|---|---|
| `runs/perception/masks/vision.json` | SAM 2.1 Tiny 批量自动分割，首批 41 张 | 类别未知的实例，按图像独立编号 |
| `runs/perception/cloud/review.usdc` | VGGT 双视角点云，共 243,667 点 | 外形检查，不能用来直接生成接触面 |
| `runs/fused/run02/result.json` | 15 帧复核图的轮廓中位误差 20.25 → 5.39 px | 与已有标定比较后保留原位姿 |
| `runs/response/fit01/result.json` | 留出记录关节 P95 从 1.231° 降至 0.117° | 历史控制配置的前向预测 |
| `runs/agent01/change.diff` | 自动生成的 4 处程序修改 | 只在受限指令集合内生成 |
| `runs/agent01/final.json` | 双模型复核退回 baseline.py | 不授权实机动作 |

### 分割和重建

PRO 6000 上先做自动掩码，再从一组静态视角预测深度、置信度和相机。VGGT 原始输出使用任意尺度，取置信度前约 60% 的点。用第一台相机的位姿确定方向与原点，用两台相机的 172.52 mm 间距定尺度。第二台相机中心残差 3.17 mm，朝向残差 0.96°。两台相机均参与定尺度，仍缺独立尺标和深度验证。200,228 个点对应到分割提案，重叠处优先保留小实例。跨视角物体身份还未统一。

模型用独立 CUDA Python 和用户提供的权重。本次使用 torch 2.7.1+cu128、torchvision、safetensors、iopath、hydra-core 和两个上游 Python 包。源码版本为 [SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) 和 [VGGT](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce)。模型权重摘要见 vision.json。源码包未捆绑权重。以下示例从项目根目录执行，输出路径须为新目录。

```bash
./twin archive ../piper-bench-twin runs/frames_new --stills --fusion
# 将选定图片放到推理主机。两个静态机位文件名须对应 project.json 里的相机键
"$VISION_PYTHON" -m twinrsi.vision sam2 models/sam2.pt runs/masks_new runs/frames_new/*.png runs/perception/bench/*.png
"$VISION_PYTHON" -m twinrsi.vision vggt models/vggt.safetensors runs/geometry_new runs/perception/bench/*.png
# 取回两个输出目录后在本机执行
./twin cloud runs/geometry_new runs/piper runs/cloud_new --masks runs/masks_new
```

`runs/piper` 为 README 中 piper 导入、build 后的工位。本次 VGGT 使用 scene_042737 的 cam_high 和 cam_low。图像需同尺寸、横向、静态且与 fit 输入哈希一致。移动手臂的不同帧不能当成同一静态场景。

### 机械臂轮廓

通用输入包括米制三角网格、每个顶点所属的连杆、每帧由关节正向运动学求得的 world_from_link 和观测掩码。射线求 CAD 可见边界，按像素距离场做鲁棒拟合，固定高度、俯仰和滚转，只改变水平平移和偏航。用轮廓双向距离和区域 IoU 比较同帧。更换机器人需要转换网格与运动学数据，深色外观筛选只用于当前 PiPER。

```bash
# 新环境按需装 uv pip install -e '.[registration]'。PiPER 导入另需其原有离线工具
./twin archive ../piper-bench-twin runs/arm_new --masks runs/masks_new --fusion
./twin contour runs/arm_new runs/arm_new/fit --reference ../piper-bench-twin/outputs/narcissus/cam_high.json
```

第一轮 39 帧里 3 帧因掩码面积不足拒绝。第二轮加入深色连通区域，换了相同留出视频中的采样时刻。18 帧拟合、6 帧验证、15 帧复核，39 帧均计入。已有位姿在验证集为 6.56 px、IoU 0.737，新方案为 6.56 px、0.736。复核集已有位姿为 6.08 px、0.809，新方案为 5.39 px、0.814。验证集未超过已有位姿，未采用。最差复核帧 test_86_112 的轮廓距离 P95 仍有 269 px，需要复查遮挡和离群掩码。这批是开发复核，与之前的单向轮廓距离口径不同。

### 关节辨识和代码改写

```bash
./twin archive ../piper-bench-twin runs/logs_new
./twin dynamics runs/logs_new runs/id_new
./twin agent runs/logs_new runs/id_new runs/search_new
./twin physics prepare runs/logs_new runs/search_new runs/test_new
# 独立 Isaac Python，用场景包与匹配的测试输入
"$ISAAC_PYTHON" -m twinrsi.physics run runs/piper/bundle runs/test_new runs/physx_new
./twin decision runs/piper/bundle runs/search_new runs/test_new runs/physx_new runs/search_new/final.json
```

通用日志使用 manifest.json 记录通道顺序、配置、整段分组和各 NPZ 的 SHA-256。NPZ 含 t 秒、command 和 actual 两个同形的弧度数组。按整段分成 6、2、5 个记录。用指令变化历史拟合非线性有限冲激响应模型，比较 1 到 4 步的历史长度。实际关节只用作标签。相同索引包含插值和采集相位效应，无法单独分出 CAN 延迟、关节摩擦、质量或重力下垂。忽略两个夹爪通道。历史条件为 10 Hz 控制、50 Hz 插值、速度 50%，不得外推到另一控制配置。

留出集 922 帧，12 关节共 11,064 个标量。朴素基线假设角度等于当时指令。辨识后 P95 为 0.117°，最大 0.621°，最差为左 J2。

代码生成器在 7 种表达式中搜索，逐轮生成 Python，保留完整轨迹统计与差异。没有接入自由改写仓库的通用大模型。候选在拟合出的响应模型中由 1.227° 降至 0.296°（跟踪 P95）。该阶段的 result.json 只判断预测模型内的表现。最终看 final.json。

Isaac 使用 250 Hz PhysX TGS、50 Hz 线性插值、10 Hz 参考、固定夹爪开度，沿用工作台仿真关节增益 70000 / 1000。只在初始化时设关节状态，随后逐步跟踪目标。每段均从相同起点完整跑基线和候选。该实验复核历史跟踪动作，未检查咖啡任务成功率或接触力。

| 关节跟踪误差 | 原策略 | 新策略 |
|---|---:|---:|
| 汇总 P95 | 0.999° | 0.878° |
| 均值 | 0.358° | 0.451° |
| 最大值 | 33.409° | 32.538° |

5 段中 4 段 P95 变差。最差为 ep_86 第 63 个采样索引左 J6。两版均有大偏差，原策略只保留为对照。

**0.4 查清了原因。** 33° 是左夹爪撞上场景里的备用杯，右臂的大误差多数是右手上的笔戳进桌面。真机录这些日志时两样都不在。关节驱动也没有真机那样的滞后。改正后同样 5 段的最大误差降到 6.7°，见 [0.4 的结果记录](release-04.md)。
