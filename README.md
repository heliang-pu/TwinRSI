# TwinRSI 0.4

给真实的机械臂工位做一个数字孪生，用真机日志和照片标定它，让机器人程序在里面一轮轮自己改进，最后用没人看过的考题考一次。考过的程序存成文件，上不上真机由人决定。

现在的工位是双臂 PiPER 加咖啡机，任务是把一只纸杯从托盘搬到出液口下面。TwinRSI 全程离线，自己不连接机器人。

## 闭环

```mermaid
flowchart TB
    subgraph real ["真实工位"]
        A["标定板照片"]
        B["真机日志"]
        C["真机放杯记录"]
        H["人确认后上真机<br/>记录器存下这次运行"]
    end
    subgraph twin ["数字孪生"]
        S["场景<br/>CAD、照片 → USD"]
        D["手臂响应模型"]
        M["measured.json<br/>每个量的最可能值和误差范围"]
        W["抽出几百个工位<br/>新旧程序在同一批工位上比"]
    end
    subgraph rsi ["自我改进"]
        P["提一个改法<br/>人、Coding Agent、模型、随机搜索"]
        G{"三关都过？"}
        E["封存考试<br/>只考一次"]
        F["best.json"]
    end
    A --> M
    B --> D --> M
    C --> M
    S --> W
    M --> W
    P --> W --> G
    G -->|"没过，丢掉"| P
    G -->|"过了，留下再改"| P
    G -->|"改够了"| E
    E -->|"通过"| F --> H
    H -.->|"下一轮标定"| B
    H -.-> C
```

## 开始用

在 4090 上：

```bash
cd ~/workspace/TwinRSI
./twin loop examples/cup-loop.json runs/cup_loop01              # 标定，再自己改几轮，停在考试前
./twin loop examples/cup-loop.json runs/cup_loop01 --rounds 4   # 接着改四轮
./twin loop examples/cup-loop.json runs/cup_loop01 --exam       # 考试，只有一次。通过才写出 best.json
```

每次跑完看 `runs/cup_loop01/review.md`：标定得怎么样，每一轮改了什么、为什么留下或丢掉，考试过没过。做完的步骤不会重做，中断了再跑同一行就能接上。

想自己出主意，或者让 Codex、Claude Code 出主意，把写好的程序放进 `examples/proposals/` 再跑第二行，它会先试这些。写法见[杯子任务](docs/task.md)。

每一步也能单独跑：

| 命令 | 做什么 |
|---|---|
| `twin rollouts` | 导入真机日志，编码器读数封存起来，只批改一次 |
| `twin servo` | 从真机日志求手臂怎么跟随指令 |
| `twin landing` | 在孪生里原样重跑真机跑过的程序，比杯子落在哪 |
| `twin calibrate` | 把量过的东西合成 `measured.json` |
| `twin trials` | 一个程序在几百个抽出来的工位上试 |
| `twin improve` | 提改法、比较、留下或丢掉、考试 |
| `twin recorder` | 检查一次真机运行：手臂还是不是标定时的样子 |
| `twin run`、`init`、`build`、`tune` 等 | 搭场景、渲染、调灯光，见[工位场景](docs/scene.md) |

## 做到哪一步了

- **手臂响应准。** 60 段从没用过的真机日志，孪生预测的关节角度误差 P95 是 0.15° 和 0.19°。假设手臂立刻到位是 1.08° 和 1.68°。
- **落点接近。** 四次真机放杯，孪生直接预测差 5.9 毫米，扣掉另外三次的平均偏差后差 1.2 毫米。四次都在同一个晚上。
- **闭环已经接通，还没有正式跑过。** 用真实文件、每组只放 6 次从头走过一遍，各步都接得上。现在还没有“改进后成功率多少”的结论。
- **`best.json` 还不能直接喂给真机程序。** 真机那边缺一个执行这种步骤的适配器，见[杯子任务](docs/task.md)最后一节。
- **真机记录器还没有接进 tablet_tap。** 要加的几行写在[标定](docs/calibration.md)里。

所有数字和作废的结果都在 [0.4 的结果记录](docs/release-04.md)。

## 哪些是量的，哪些是猜的

| 量出来的 | 猜的 |
|---|---|
| 手臂的延迟、时间常数、加速度、最高速度，以及不同录制之间差多少 | 杯子质量、手指和托盘的摩擦 |
| 顶部相机和手臂在托盘、出液口差多少，以及这个数能信几分 | 九种干扰的大小和出现的频率 |
| 杯子宽度和高度、相机读数的抖动 | 速度设置不是 50 时的最高速度 |

程序要在“按量出来的范围抽的工位”上不变差才会留下。在猜出来的干扰上变好还不够。

## 装在新机器上

```bash
uv venv --python 3.11
uv pip install -e '.[test,loop]'
.venv/bin/python -m pytest -q
.venv/bin/python scripts/smoke_loop.py examples/cup-loop.json /tmp/smoke_loop    # 有现场数据时，一分钟看闭环接不接得上
```

4090 上的 MuJoCo 装在另一个环境里，`twin` 会读 `.venv/registration-python` 找到它，对应的自检用 `scripts/test_engine.sh`。渲染和 PhysX 复核另外需要 Isaac Sim 5.1。

现场照片、资产和真机日志不在仓库里，默认留在 `runs/`，不要公开上传。没有这些数据时，可以跑自检和[自带的夹具台样例](docs/scene.md)。

## 文档

| 想做什么 | 看哪份 |
|---|---|
| 写程序、看懂三关和考试、上真机的输入输出 | [杯子任务](docs/task.md) |
| 标定、加入新的真机数据 | [标定](docs/calibration.md) |
| 看所有结果 | [0.4 的结果记录](docs/release-04.md) |
| 搭场景、接新工位 | [工位场景](docs/scene.md)、[新工位指南](docs/new-station.md) |
| 换成 Qwen、GPT、Claude 来提改法 | [切换 Coding Agent](docs/coding-agent.md) |
| 查旧版本 | [0.3](docs/release-03.md)、[0.2](docs/loops.md) |

## 参考

- **Narcissus**（[arXiv 2612.26114](https://arxiv.org/abs/2612.26114)）：快的物理引擎、同种子对比、把真机的毛病做成干扰、真机反馈修正孪生、冻结后在新摆法上考。
- **RoboRAS**（[arXiv 2612.12589](https://arxiv.org/abs/2612.12589)）：误差范围从标定里算出来，孪生表示不了的误差归到它能改的量上，成功率报置信下限。它的代码是非商用许可，这里没有使用，全部按论文重写。

这里只实现了两篇论文的一部分，不能当成它们的复现。
