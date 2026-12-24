# 在 TwinRSI 中切换 Coding Agent

工作站示例默认使用本机 Ollama 的 Qwen。选择云模型时，先在当前终端或密钥管理器中设置对应环境变量。请勿把密钥写进 JSON、项目文件或命令行参数。下表中的模型 ID 是示例，实际需使用账号有权限且支持结构化输出的模型。

| 后端 | 命令行选项 | 环境变量 |
|---|---|---|
| OpenAI GPT | `--openai gpt-5-mini` | `OPENAI_API_KEY` |
| Anthropic Claude | `--anthropic claude-sonnet-4-6` | `ANTHROPIC_API_KEY` |
| Ollama | `--ollama qwen2.5vl:3b` | 无 |

此处使用 [OpenAI Responses API](https://developers.openai.com/api/docs/guides/structured-outputs) 和 [Anthropic Messages API](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)。TwinRSI 不读取个人聊天记录或 CLI 登录凭据。云端请求可能产生费用。

## 单轮测试

在已有历史日志与辨识结果的工作站上任选一条。每次使用新输出目录。

```bash
cd ~/workspace/TwinRSI
./twin agent runs/response runs/response/fit01 runs/gpt_01 --openai gpt-5-mini --rounds 1
./twin agent runs/response runs/response/fit01 runs/claude_01 --anthropic claude-sonnet-4-6 --rounds 1
```

每轮发一次请求。单独运行 `agent` 只做离线响应模型验证。查看输出目录的 `model_0.json`、`change.diff` 和 `result.json` 可核对请求正文、返回模型、改动和验证结果。

## 完整 Isaac 实验

```bash
cd ~/workspace/TwinRSI
source .venv/pro6000.env
./twin run examples/bench-run.json runs/isaac_claude_01 --fresh --anthropic claude-sonnet-4-6
```

把最后两个参数换成 `--openai gpt-5-mini` 可切到 GPT。可在实验配置里同时设置 `"provider": "anthropic"` 和 `"model": "claude-sonnet-4-6"`。命令行优先。只配置 model 时沿用 Ollama，两项都省略时使用固定表达式搜索。归档复算不发请求，也不接受命令行模型覆盖。复算自建归档时，需将配置的 provider、model 和 archive 文件路径与原实验对应。

完整工作流从已准备的感知数据开始，策略搜索运行三轮。云端接收固定任务说明、拟合集的汇总误差，以及最近通过检查的候选公式和评分。原始轨迹、照片、CAD、源文件和留出集不进入请求。服务异常、返回截断或密钥缺失时停止，不自动换模型。API 密钥不写入实验记录，也不传给新启动的 Isaac 子进程。

模型只提议关节跟踪补偿公式。TwinRSI 按白名单解析，检查静止输入和一度补偿上限，再用留出轨迹与 Isaac PhysX 进行对照。打开 `review.html` 看生成器和最终选择。实验不会向真机发送指令。

## 让模型改杯子程序

[杯子任务](task.md)用的是同一套后端。模型每次看到现在最好的程序、失败的原因和日志、以前试过什么，返回一份完整的新程序。它只能用列出来的步骤和数字，返回别的会被拒绝。

在 `examples/cup-loop.json` 的 `proposer` 里选模型。默认是本地 Qwen，`cpu` 为 `true` 时不占显卡：

```json
"proposer": {"provider": "ollama", "model": "qwen2.5vl:3b", "cpu": true}
```

换成 `{"provider": "anthropic", "model": "claude-sonnet-4-6"}` 或 `{"provider": "openai", "model": "gpt-5-mini"}` 就用云端模型，密钥放在上表的环境变量里。每一轮最多发一次请求，请求和回答存在 `lab/answer_NN.json`。请求里有程序、失败日志和杯子在台面上的坐标，没有照片、CAD 和真机日志。

`cup-loop.json` 改过以后要用新的输出目录。只想在已有的实验室里换个模型多试几轮，用：

```bash
./twin improve runs/cup_loop01/lab evolve --rounds 4 --provider anthropic --model claude-sonnet-4-6
```

Codex、Claude Code 这类能读写文件的 Agent 不用走这条路，直接看 `lab/report.json`，把新程序放进 `examples/proposals/` 就行。

这个任务还没有让任何模型真的提过。本地 3B 的 Qwen 在 0.3 的公式任务上只有第一轮给出可用的答案，不要指望它一直改进，主要还是靠提案文件和随机搜索。云端后端只用假的 HTTP 服务测过，没有真的调用过。
