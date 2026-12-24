# 标定：把工位量过的东西写进一个文件

孪生要像真的工位，靠的是真机留下的记录，不是手填的范围。`twin calibrate` 把几种记录合成一个 `measured.json`：每个量的最可能值、误差范围和来源。之后每次试验都从它抽一个工位。

```bash
./twin calibrate examples/calibration.json runs/measured01 --servo runs/servo03 --landing runs/landing03
```

`twin loop` 会自己调用这一步，平时不用单独跑。

## 进去什么，出来什么

| 输入 | 文件在哪 | 读它的程序 | 得到什么 |
|---|---|---|---|
| 腕部相机拍的标定板 | tablet_tap 的腕部标定目录，要有 `views.json`（关节读数和角点）和 `summary.json`（镜头参数） | `geometry.py` | 顶部相机和手臂在托盘、出液口各差多少 |
| 真机放杯记录 | `tablet_tap/runs/coffee/` 下的目录，要有 `plan_to_A.json`、`cup_B_top.json`、`cup_A_seen.json`、`log.txt` | `landing.py` | 同一个偏差，在任务里直接看到的 |
| 考过试的真机日志 | `runs/sealed01`、`runs/sealed02` | `servo.py` | 手臂的响应在不同录制之间差多少 |
| 真机运行记录（现在还没有） | 记录器写的 `arm.npz` | `recorder.py` | 同上，来自真正要跑的程序 |
| 手工读数 | `calibration.json` 的 `by_hand` | | 杯高、相机读数的抖动 |

`measured.json` 里的内容：

| 键 | 含义 |
|---|---|
| `place_error_mm` | 顶部相机报的位置减去手臂找到的位置，托盘 x、y 和出液口 x、y 四个数一起给，带协方差。`pictures_alone` 是只用照片的结果，`check` 是照片和真机放杯互相核对的结果 |
| `servo` | 手臂的延迟、时间常数、加速度：最可能值和不同录制之间的差别 |
| `cup` | 杯子在夹持高度的宽度、杯高、相机抖动 |
| `assumed` | 没量过、只能给范围的量：杯子质量、手指摩擦、托盘摩擦 |
| `geometry` | 照片拟合的报告：用了多少张、试过哪几种模型、没见过的照片上差多少 |
| `pins` | 配置、手臂模型、放杯结果的 SHA-256。照片和日志的在各自那一节的 `from_sha256` 里 |

## 误差范围怎么定

这部分的思路来自 RoboRAS（arXiv 2612.12589），代码按论文重写。

1. **一张照片只算一次测量。** 同一张照片里的 140 个角点共享手臂在那个姿态下的误差。把它们当成独立测量，误差范围会小得离谱：在左臂 26 张照片上，留出的照片没有一张落在它声称的 90% 范围里。
2. **范围要能盖住没见过的照片。** 每张照片轮流留出来，用其余照片预测它，再按实际差了多少来放大范围。取偏大的一头，从不缩小。
3. **简单模型优先。** 先只求相机和标定板的位置，再试着加关节零位、连杆误差。更复杂的模型要在没见过的照片上把误差降到九成以下才采用。
4. **孪生表示不了的误差，归到它能改的量上。** 孪生里的手臂严格按图纸走，所以关节零位、连杆误差、相机外参最后都折算成“相机和手臂差多少”。
5. **两种办法互相核对。** 标定板照片预测的放杯偏差，要和真机放杯看到的偏差对得上。对不上时程序会放宽照片那一边的范围，并在 `review.md` 写明“两者不符”。
6. **范围说的是下一次，不是平均值。** 只有四次真机放杯，就按四次能说明多少来放宽（Student t），不会因为取了平均就变得很准。

## 每次试验怎么用它

每次试验用一个种子抽出一整个工位：四个位置偏差一起抽，手臂的三个参数一起抽，再抽杯子。原因相同的误差会一起出现，不会互相抵消。同一个种子对所有程序都是同一个工位。

## 把新的真机数据加进来

这一步接上闭环。真机跑完以后：

1. **记录这次运行。** 在真机程序里把手臂对象包一层。以 `tablet_tap/scripts/run_plan.py` 为例：

   ```python
   sys.path.insert(0, os.path.expanduser("~/workspace/TwinRSI"))
   from twinrsi.recorder import recording

   with recording(Connecting(setup).get(), run_folder / "arm.npz") as arm:
       execute(arm, plan, ...)          # 其余参数不变
   ```

   记录器只在旁边记下程序发了什么、手臂答了什么，自己不发任何指令，也不多问手臂一句。每个目标点多花约 1 微秒。文件在运行结束时写出，中途报错也会写。写不出来只打印一行提示，不影响真机程序。它只需要 numpy。tablet_tap 目前还没有加这几行。

2. **看手臂还是不是标定时的样子。**

   ```bash
   ./twin recorder 那次运行/arm.npz --measured runs/cup_loop01/measured
   ```

   它报告模型和编码器差多少、最大滞后离真机程序 0.3 弧度的停机线还有多远，最后一行说要不要重新标定。

3. **登记。** 把 `arm.npz` 的路径写进 `examples/calibration.json` 的 `recordings`，把那次放杯的目录写进 `examples/coffee-landing.json` 的 `runs`。有问题不能用的那次，写进 `excluded` 并写明原因，不要悄悄删掉。

4. **换一个新目录再跑 `twin loop`。** 旧目录钉住了旧的输入，程序会拒绝混用。想从上一轮的成果接着改，把 `cup-loop.json` 的 `program` 指向旧目录的 `best.json`。

## 导入更多真机日志

复制一份 `examples/sealed-logs-next.json`，把 `sessions` 换成没用过的录制目录，然后：

```bash
./twin rollouts examples/sealed-logs-03.json runs/sealed03                   # 按同样的规则挑选、拷贝，编码器读数单独封存
./twin rollouts exam runs/sealed03 --servo runs/servo03 --before runs/servo02   # 先定好预测，再拆封批改，只有一次
```

挑选规则在看数据之前就定好：控制设置要相同，没有人碰过手臂，记录器没有报告丢帧和关节跳变。每一条被拒的原因都会计数。没考过的批次不能拿来拟合，程序会拒绝。考过之后它就成了练习材料，可以写进 `calibration.json` 的 `logs`。

## 目前的局限

- 四次真机放杯来自同一个晚上，每天之间差多少还不知道。
- 杯子的质量、手指和托盘的摩擦没有量过，只是假设的范围。
- 腕部照片和放杯都只用了左臂。右臂的照片有 28 张，还没有对应的任务。
- 速度设置 50 之外的响应，是按最高速度和设置成正比推的。
- 总线卡顿有多频繁、多久没有量过，只放在干扰测试里。
