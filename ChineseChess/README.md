# 楚河汉界

一个用 Python 和 PyQt5 绘制的中国象棋桌面游戏。暖木纹棋盘、双环棋子和落子标记由 Qt 实时绘制。棋子字形使用本机的华文行楷 `STXINGKA.TTF`。

![一局正在进行的中国象棋](preview.png)

## 启动

在 Windows 中双击 `启动象棋.cmd`。它会直接使用本机的 `F:\Anaconda\envs\mcm\pythonw.exe`。也可以在项目目录中运行：

```powershell
conda activate mcm
python -m xiangqi
```

如需改用自己的行书字体，将 `XIANGQI_SCRIPT_FONT` 指向包含棋子汉字的 TTF 或 OTF 文件。

## 对弈

- 两人在同一台电脑上交替落子。选中棋子后，圆点表示空格落点，外圈表示可吃的棋子。
- 右侧棋谱按回合更新。悬停在走法上可查看其 ICCS 坐标。`Ctrl+Z` 悔棋，`F` 翻转棋盘，`Ctrl+N` 新开一局，`F1` 查看规则。
- 用 `Tab` 将焦点移到棋盘后，可用方向键选择交叉点，按 `Enter` 选子或落子，按 `Esc` 取消选择。
- 内置规则覆盖七种棋子的走法、将军、将死和困毙。长将、长捉、重复局面及赛事和棋规则由接入方通过自定义规则裁定。 [世界象棋联合会《世界象棋规则》](https://www.wxf-xiangqi.org/images/wxf-rules/2018_World_XiangQi_Rules_English2018.pdf)

## 与训练模型对弈

启动游戏后，点击右上角「加载模型…」，选择远程训练产出的 `.safetensors` 文件。模式下拉菜单提供本地双人、人执红、人执黑和机机对战。人执黑时棋盘自动翻转，模型先走。机机对战由同一模型轮流执红黑，点击「暂停对战」和「继续对战」控制对弈，悔棋时自动暂停。人机模式下，模型已应手时悔棋撤回双方各一步。

推理设备可选 CPU、DirectML GPU 和 CUDA GPU。当前 mcm 环境已检测到 Intel Iris Xe 和 `torch-directml`，可选择「GPU · DirectML」。模型加载、推理与落子搜索在独立常驻进程的固定线程中执行，界面显示实际设备和模型 epoch。切换模式或设备会重新开局。推理进程发生异常时，界面显示错误，可重新加载模型或选择 CPU，诊断信息保存在 `logs/inference.log`。关闭窗口会结束对应的推理进程。DirectML 使用 DirectX 12，Vulkan 和 OpenCL 需要其他推理后端，本版本提供 CPU 和 DirectML 路径。

在 Windows PowerShell 中下载服务器当前最佳模型，脚本会复制远端快照、校验 SHA256 并验证本地推理，再保存到 `models/best.safetensors`。需要已有的服务器 SSH 登录权限。服务器 SSH 恢复连接后运行

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\download_best_model.ps1
```

启动器会自动加载存在的 `models/best.safetensors`。也可通过阿里云控制台下载服务器 `/root/ChineseChess/runs/cpu-20261127-continuous/best.safetensors`，保存到这个本地路径。

仓库附带 2026-11-28 从服务器导出的最佳模型快照，epoch 为 15。epoch 表示训练记录，棋力仍需通过实际对局评估。服务器继续训练时，本地快照可通过上述下载脚本更新。

也可以从项目目录启动并指定搜索次数。`--simulations 0` 使用网络直接落子，可以对照搜索带来的提升。

```powershell
conda activate mcm
python -m xiangqi --model .\models\xiangqi-master.safetensors --simulations 64
python -m xiangqi --model .\models\best.safetensors --mode selfplay --device directml --simulations 64
```

模型模式与训练共用简化规则。同样的盘面且同一方行棋第三次出现时判和。正式比赛的长将和长捉裁决属于另一套规则。

## 在 NVIDIA 训练机上训练

将项目复制到训练机。在该机的 Python 3.10 或更新环境里安装 PyTorch 2.4 或更新的 CUDA 版及 `safetensors`，并准备可运行的 Pikafish 及其配套 NNUE 权重。先确认 `python -c "import torch; print(torch.cuda.is_available())"` 输出 `True`。 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) · [Safetensors 安装指引](https://huggingface.co/docs/safetensors/installation) · [Pikafish 官方发布](https://github.com/official-pikafish/Pikafish/releases)

以下命令在训练机的项目根目录执行。参数是首轮验证规模，可按实测吞吐调整。

```bash
# 1. 皮卡鱼多候选标注。若引擎需要显式权重，可添 --net /path/to/pikafish.nnue
python -m xiangqi.learning teach --engine /path/to/pikafish --games 128 --nodes 40000 --seed 42 --out data/teacher.jsonl
python -m xiangqi.learning teach --engine /path/to/pikafish --games 16 --nodes 40000 --seed 43 --out data/validation.jsonl

# 2. 蒸馏策略和价值，导出基线权重
python -m xiangqi.learning train --device cuda --data data/teacher.jsonl --validation data/validation.jsonl --epochs 5 --out models/distilled.safetensors

# 3. 用基线模型分批跑 MCTS 自博弈
python -m xiangqi.learning selfplay --device cuda --model models/distilled.safetensors --games 128 --batch-games 32 --simulations 64 --seed 209 --out data/selfplay-01.jsonl

# 4. 混合老师和自博弈样本，继续训练
python -m xiangqi.learning train --device cuda --init models/distilled.safetensors --data data/teacher.jsonl data/selfplay-01.jsonl --lr 0.0003 --epochs 3 --out models/xiangqi-master.safetensors

# 5. 相同开局红黑互换，比较新旧模型
python -m xiangqi.learning arena --device cuda --model models/xiangqi-master.safetensors --opponent models/distilled.safetensors --pairs 32 --simulations 64 --opponent-simulations 64 --seed 301
```

- `teach` 调用 UCI `MultiPV`。候选评分转为策略分布，首选评分映射到当前行棋方的价值。默认从不同合法开局继续生成局面。皮卡鱼提前判定结束的棋局会停止采样。 [Pikafish UCI 协议](https://www.pikafish.com/wiki/en/reference/uci-protocol.html)
- `selfplay` 批量评估多局的 MCTS 叶节点，用访问次数监督策略，用完局结果监督价值。达到 `--max-plies` 的截断局只训练策略。换 `--seed` 和输出路径即可生成更多分片。
- `train` 每个 epoch 写出可直接在本地加载的模型。`--init` 复用权重并重新初始化优化器。`--batch-size` 控制训练显存，`--batch-games` 控制并行自博弈的推理规模。
- `arena` 单列截断盘数，总分中截断按半分计。把任意一方的搜索次数设为 `0`，可以测该权重的直接落子表现。

通过评测后，将选中的 `.safetensors` 复制回本地并加载。模型文件带有网络架构和规则版本，可用训练机 GPU 导出并在游戏机 CPU 上读取。

## 扩展 API

`xiangqi.game` 只依赖 Python 标准库，可以单独导入到测试、服务端或模型进程。坐标为 `(row, col)`，以黑方在上时的左上角 `(0, 0)` 为原点。翻转棋盘只影响显示。

| 接口 | 用途 |
| --- | --- |
| `Game(rules=..., position=...)` | 注入规则或残局。覆盖 `Rules.legal_moves`、`apply`、`in_check`、`status` 可调整行为，`status` 可以读取此前的局面。 |
| `game.snapshot` | 读取局面、胜负状态、棋谱和递增版本号。返回不可变快照。 |
| `game.request_move()` | 原子地获取快照及其合法走法。可选传入起点，仅获取该棋子的走法。 |
| `Agent.choose_move(request)` | 人机棋力模型的接口。接收 `MoveRequest` 并返回 `Move` 或 `None`。 |
| `game.submit(move, expected_revision=...)` | 校验并提交走法，返回 `MoveRecord`。过期版本抛出 `StalePosition`，非法走法抛出 `IllegalMove`。 |
| `Position`、`Move` 的 `to_payload()` / `from_payload()` | 局面及走法的 JSON 字典编解码。棋子编码 `R H E A K C P` 分别对应车、马、象、士、将、炮、卒。大写为红，小写为黑，`.` 为空。 |
| `GameWindow(game, human_sides=..., mode_name=...)` | 指定界面可以操作的阵营，并设置模式名称。`snapshot_changed` 在界面刷新到新版本后发出信号。 |

模型接入示例：

```python
from xiangqi.game import Agent, Game, Move, MoveRequest


class FirstLegalMove:
    def choose_move(self, request: MoveRequest) -> Move | None:
        return next(iter(request.legal_moves), None)


game = Game()
agent: Agent = FirstLegalMove()
request = game.request_move()
move = agent.choose_move(request)
if move is not None:
    record = game.submit(move, expected_revision=request.snapshot.revision)
    print(record.notation)
```

内置模型通过 `NeuralAgent.from_checkpoint(path, simulations=64, device="cpu")` 创建，并实现 `Agent.choose_move`。自定义模型也可以把黑方的 `MoveRequest` 交给工作线程，返回结果时按原版本提交，再在 Qt 主线程调用 `window.refresh()`。

接入联网对弈时，服务端每局可维护一个 `Game`，校验玩家阵营后调用 `submit`。客户端可设置 `allow_local_match_controls=False`，并传入 `submit_move(move, local_revision)` 回调，将落子请求放入网络发送队列。请求应携带服务端最后确认的版本号。回调收到的 `local_revision` 用于标识客户端生成该请求时的快照。客户端收到服务端确认走法后，将它提交到本地 `Game` 并在 Qt 主线程调用 `window.refresh()`。重新同步时，从初始局面重放服务端棋谱即可恢复本地记录。棋盘的落子坐标与窗口尺寸、视角无关。

## 测试

```powershell
conda activate mcm
python -B -m unittest discover -s tests -v
```
