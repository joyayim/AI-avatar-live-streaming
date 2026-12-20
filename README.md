<p align="center">
  <img src="docs/assets/avatar-live.svg" width="112" height="112" alt="AI Avatar Live Streaming 项目标志">
</p>

<h1 align="center">AI Avatar Live Streaming</h1>

<p align="center"><strong>Apple Silicon Mac 上的 AI 数字人直播工作台</strong></p>
<p align="center">让数字人开口说话、回复直播弹幕，再通过 OBS 把画面和声音送进直播间。</p>

<p align="center">
  <a href="#1-准备环境"><img src="docs/assets/badge-platform.svg" alt="平台：Apple Silicon"></a>
  <a href="#2-下载并安装"><img src="docs/assets/badge-python.svg" alt="Python 3.12"></a>
  <a href="#接入-obs"><img src="docs/assets/badge-obs.svg" alt="推流：OBS"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="许可：AGPL-3.0"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#控制台操作">控制台操作</a> ·
  <a href="#接入-obs">OBS 接入</a> ·
  <a href="README-Mac直播指南.md">进阶指南</a> ·
  <a href="#故障排查">故障排查</a>
</p>

---

## 项目概览

| 功能 | 你可以做什么 |
| --- | --- |
| 本地数字人 | 用 LiveTalking / Wav2Lip 驱动人物口型，在浏览器中预览画面和声音。 |
| 直播互动 | 手动口播，或让大模型按主播人设回复弹幕；支持过滤、排队和礼物优先。 |
| 自定义主播 | 切换系统语音、Edge TTS 或 MLX OmniVoice，导入个人音色、形象和动作素材。 |
| OBS 舞台 | 使用完整舞台，或将数字人画面与透明文字层分开排版。 |
| 云端渲染 | 可选 Vidu S3，把画面交给云端渲染，继续在 Mac 上运行导播与语音合成。 |

**第一次用？** 从下面的本地口播测试开始。看到画面、听到声音并确认口型后，再开启大模型回复或配置 OBS。

## 快速开始

本教程先用 **LiveTalking + macOS 系统语音** 完成首测，无需 LLM API Key。仓库包含源码和配置模板；Wav2Lip 权重、示例形象及个人素材需要另行准备。只使用 Vidu 的读者可完成安装后直接跳到 [Vidu 云端渲染](README-Mac直播指南.md#vidu-云端渲染)。

### 1. 准备环境

使用 Apple Silicon Mac 的原生终端，建议至少 16 GB 内存。首次下载依赖和模型需要联网。准备以下工具：

1. 在「终端」运行 `xcode-select --install`。系统提示已安装即可继续。
2. 按 [Homebrew 安装说明](https://brew.sh/) 安装 Homebrew，并完成安装结束时提示的 `brew shellenv` 配置。
3. 重新打开终端，安装并检查工具：

   ```bash
   brew install uv ffmpeg git
   uname -m
   uv --version
   ffmpeg -version
   git --version
   ```

**检查点：** `uname -m` 返回 `arm64`。若返回 `x86_64`，退出通过 Rosetta 启动的终端，换用原生终端再安装。

### 2. 下载并安装

选择存放项目的目录，在终端执行：

```bash
git clone https://github.com/joyayim/AI-avatar-live-streaming.git
cd AI-avatar-live-streaming
bash scripts/setup-mac.sh --basic
```

下文的命令默认在项目根目录执行。如果用 GitHub 的 **Code → Download ZIP** 下载，解压后进入解压目录，从 `bash scripts/setup-mac.sh --basic` 开始。

脚本用 `uv` 创建两套 Python 3.12 环境：`LiveTalking/.venv` 负责口型和视频，`director/.venv` 负责导播。首次会由 [配置模板](director/config.example.json) 生成 `director/config.json`，已有配置会保留。基础安装完成后，还需要按[第 4 步](#4-配置并启动)切换语音设置。

**检查点：** 终端提示「依赖安装完成」，且 `director/config.json` 已存在。

### 3. 准备模型与示例形象

在 [LiveTalking 上游下载说明](LiveTalking/README.md#21-下载模型) 的网盘入口获取这两个文件，先放进 Mac 的「下载」文件夹：

| 下载文件 | 用途 | 放置结果 |
| --- | --- | --- |
| `wav2lip256.pth` | 256 分辨率口型权重 | `LiveTalking/models/wav2lip.pth` |
| `wav2lip256_avatar1.tar.gz` | 预处理好的示例人物 | `LiveTalking/data/avatars/wav2lip256_avatar1/` |

在项目根目录复制权重并解压形象。若下载到其它目录，替换下列命令中的源路径：

```bash
mkdir -p LiveTalking/models LiveTalking/data/avatars
cp "$HOME/Downloads/wav2lip256.pth" LiveTalking/models/wav2lip.pth
tar -xzf "$HOME/Downloads/wav2lip256_avatar1.tar.gz" -C LiveTalking/data/avatars
ls -lh LiveTalking/models/wav2lip.pth
ls LiveTalking/data/avatars/wav2lip256_avatar1
```

**检查点：** 权重已重命名为 `wav2lip.pth`；示例形象目录直接包含 `full_imgs/`、`face_imgs/`、`coords.pkl`，中间没有多套一层同名目录。也可以[从自己的视频生成形象](README-Mac直播指南.md#从视频创建形象)，再用生成的 ID 继续。

### 4. 配置并启动

1. 用文本编辑器打开 **`director/config.json`**。在现有配置中按下表修改对应字段，保留其它键和 JSON 格式：

   | 字段 | 首次口播测试值 |
   | --- | --- |
   | `renderer.provider` | `"livetalking"` |
   | `livetalking.avatar_id` | `"wav2lip256_avatar1"`，或第 3 步准备好的自定义 ID |
   | `tts.provider` | `"say"` |
   | `llm.base_url` 和 `llm.model` | 两项都填 `""`，暂时跳过大模型服务 |

2. 保存配置，在项目根目录启动：

   ```bash
   ./启动-数字人直播-Mac.command
   ```

   也可在 Finder 中双击 [启动脚本](启动-数字人直播-Mac.command)。终端窗口保持打开；导播就绪后会自动打开主播控制台。

3. 若浏览器没有自动打开，复制以下地址到浏览器：

   | 页面 | 默认本机地址 |
   | --- | --- |
   | 主播控制台 | `http://127.0.0.1:8795/console` |
   | 竖屏舞台 | `http://127.0.0.1:8795/stage` |
   | 抖音横屏舞台 | `http://127.0.0.1:8795/stage?layout=douyin` |
   | 形象管理（仅 LiveTalking） | `http://127.0.0.1:8010/avatars.html` |

**检查点：** 终端显示 LiveTalking 与导播就绪，并且能打开主播控制台。如果已有旧服务在运行，启动器可能复用它；切换形象或渲染器前先[停止原服务](#日常启停与更新)。

### 5. 让数字人说第一句话

1. 在控制台顶部点 **「竖屏舞台 /stage」**；新页面中点 **「点击开启画面和声音」**，等人物出现。
2. 回到 **「即时口播 & 语音热机」**，确认「语音引擎」选的是 `say`。
3. 输入 `大家好，欢迎来到我的直播间。`，点击 **「直接播报（TTS + 嘴型）」**。
4. 回到舞台，确认有声音、字幕出现、人物嘴部随语音运动。

> [!TIP]
> 本地直接播报无需点「开播」。舞台页负责建立音视频连接；只打开控制台时，口播可能只在日志中显示「空跑」。首测只开一个舞台页，确认通过后再添加 OBS。

## 控制台操作

### 开启大模型与自动回复

按需求选择一种大模型。云端及 Ollama 可在 **「大模型（LLM）与人设」** 中填写并点击 **「保存配置」**；本地 MLX 还需安装依赖并重启整套服务。

| 方案 | Base URL | 模型名 | API Key |
| --- | --- | --- | --- |
| 本地 MLX | `http://127.0.0.1:11435/v1` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | `local-mlx`（占位） |
| 本机 Ollama | `http://127.0.0.1:11434/v1` | 例如 `qwen2.5:7b`，以 `ollama list` 为准 | `ollama`（占位） |
| DeepSeek 或其它兼容接口 | DeepSeek 预设为 `https://api.deepseek.com/v1` | 使用服务商为账号开通的模型名 | 你的服务商密钥 |

1. 本地 MLX：先停止服务，执行 `bash scripts/setup-mac.sh --mlx`，按上表还原 `director/config.json` 的 `llm.base_url`、`llm.model` 和 `llm.api_key`，再启动。首次需要下载模型。Ollama 则需先在自己的客户端启动服务并拉取所填模型。
2. 保持舞台开启，用控制台的 **「以助理对话（走 LLM）」** 问一句 `请用一句话介绍自己。`，确认数字人能生成并读出回复。
3. 在 **「开播与场控」** 点 **「开播」**，开启自动调度。
4. 在 **「模拟弹幕 & 调度规则」** 输入昵称和 `你好，今天聊点什么？`，点击 **「发送弹幕」**。观察「执行记录」以及舞台的字幕和声音。
5. 保留「礼物优先」策略，在有待处理弹幕时发送一条礼物值大于 `0` 的消息，观察礼物在待处理队列中的调度顺序。这是本地模拟，不会产生平台交易。

**「开播」开启导播调度。** 对外推流从 OBS 或直播伴侣启动；Vidu 模式还会在你确认后创建计费会话。

### 日常操作速查

| 我想做什么 | 在哪里操作 |
| --- | --- |
| 让主播读原文或临时插播 | **即时口播 & 语音热机 → 直接播报（TTS + 嘴型）** |
| 让大模型临场写一句再读 | **即时口播 & 语音热机 → 以助理对话（走 LLM）** |
| 停止当前语音、处理下一条或清除上下文 | **开播与场控 → 打断说话 / 立即下一条 / 清空记忆** |
| 改主播语气、人设和话题边界 | **大模型（LLM）与人设 → 编辑人设 persona.md → 保存人设** |
| 切换语音或导入自己的音色 | **即时口播 & 语音热机 → 语音引擎 / 克隆音色**，参见 [语音与克隆音色](README-Mac直播指南.md#语音与克隆音色) |
| 换形象、服装或导入挥手等动作 | 参见 [自定义形象与动作](README-Mac直播指南.md#自定义形象与动作) |

### 接入真实弹幕

- **B 站：** 在控制台填写 **「B站直播间号」**，点击 **「连接B站弹幕」**。观察连接状态，再从该直播间发一条弹幕确认入队。启用自动回复时，保持舞台连接并点击「开播」。结束后点「断开」。
- **抖音：** 本仓库提供弹幕转发脚本，需要另行运行兼容的 WebSocket 采集服务。参见 [平台弹幕与通用接口](README-Mac直播指南.md#平台弹幕与通用接口)。

## 接入 OBS

先用第 5 步验证本机音画，并在同一台 Mac 安装 [OBS Studio](https://obsproject.com/)。第一次接入建议用「完整竖屏舞台」：

1. 在 OBS 新建场景；在「设置 → 视频」将画布设为所选布局的尺寸。
2. 在「来源」点 **`+` →「浏览器」**，复制对应 URL，并填写相同的源宽高。
3. 对含画面的浏览器源勾选 **「通过 OBS 控制音频」**。在控制台播报一句，确认 OBS 混音器有电平；如果浏览器预览也在出声，可以静音或关闭预览。
4. 先录制一小段并回放，检查画面、口型、字幕和声音。确认后，在 OBS 设置平台推流信息，由你手动点 **「开始直播」**。

| 布局 | 宽 × 高 | OBS 浏览器源 URL |
| --- | --- | --- |
| 完整竖屏舞台 | `1080 × 1920` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all` |
| 抖音横屏舞台 | `1296 × 1080` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all&layout=douyin` |
| 仅数字人画面 | `1080 × 1920` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=avatar` |
| 竖屏透明文字层 | `1080 × 1920` | `http://127.0.0.1:8795/stage?overlay=1` |
| 抖音横屏透明文字层 | `1296 × 1080` | `http://127.0.0.1:8795/stage?overlay=1&layout=douyin` |

分层排版时，将文字层放在画面层上方。文字层没有数字人的音视频；使用仅数字人画面时，在最终直播画面中保留清楚可见的 AI 生成标识。

使用脚本建场景见 [OBS WebSocket](README-Mac直播指南.md#用-obs-websocket-建场景)；Windows 虚拟机里的 OBS 和哔哩哔哩直播姬见 [Parallels 接入](README-Mac直播指南.md#parallels-与直播姬)。

### 日常启停与更新

- **开播前：** 双击启动脚本，打开舞台并口播一句热机。确认 OBS 混音器和画面后，按需开启导播自动回复，再开始平台推流。
- **下播后：** 先停止平台推流，再点控制台「下播」。使用 Vidu 时确认计费会话已结束。最后在启动脚本所在的终端按 `Ctrl+C`；单独启动的 Ollama、弹幕转发工具和已被复用的服务分别到原终端停止。
- **更新代码：** 停止服务并保存本地改动，Git 克隆的版本执行 `git pull --ff-only` 后，按原模式重跑 `bash scripts/setup-mac.sh --basic` 或 `bash scripts/setup-mac.sh --mlx`。ZIP 版重新下载并迁移自己的配置和素材。更新脚本保留本机配置；新增字段可从 [配置模板](director/config.example.json) 对照补充。

## 故障排查

| 现象 | 先检查这里 |
| --- | --- |
| 启动提示缺少 `.venv/bin/python` | 确认在项目根目录执行过安装脚本；`uv` 或 `ffmpeg` 找不到时，先检查终端的 Homebrew `PATH`。 |
| `git` 提示未接受 Xcode 许可 | 完成 Xcode 首次初始化，或运行 `sudo xcodebuild -license` 并按提示处理，再重试。 |
| 权重缺失、形象不完整或尺寸报错 | 检查 `wav2lip.pth`、`avatar_id`、`coords.pkl` 和两个帧目录。默认口型模型要求匹配的 256 权重与人脸数据。 |
| 日志显示「空跑」或舞台没画面 | 打开舞台并点「点击开启画面和声音」。再检查 `/api/health` 的 `renderer_provider` 和 `renderer_ready`。 |
| 有画面但没声音 | 检查标签页静音、系统输出和控制台 TTS 日志。`say` 音色缺失时运行 `say -v '?'`，再修改 `tts.say_voice`。OBS 另查浏览器源的音频选项。 |
| 能直接口播，弹幕不回复 | 确认控制台已经「开播」，「以助理对话」能生成回复，弹幕没有被拦截；再看「排队中」和「执行记录」。 |
| 首次启动慢或口型卡顿 | 先检查日志是否正在下载模型。关闭多余的舞台会话；也可用 `say` 或云端 LLM 分开定位负载。 |
| 修改形象后仍显示旧画面 | 在原终端停止正在运行的 LiveTalking 后重启，再刷新舞台；仅刷新配置无法改变已运行进程的默认形象。 |

```bash
curl http://127.0.0.1:8795/api/health
tail -n 80 director/logs/director.log
```

`renderer_ready` 表示渲染器就绪；还需以舞台画面和声音判断音视频是否接通。完整诊断命令、端口冲突和 Vidu 排查见[进阶指南](README-Mac直播指南.md#诊断与接口)。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [`scripts/setup-mac.sh`](scripts/setup-mac.sh) · [启动脚本](启动-数字人直播-Mac.command) | 安装依赖、启动和停止本地服务 |
| [`director/`](director/) | 导播、LLM、语音、弹幕、控制台与 OBS 舞台 |
| [`LiveTalking/`](LiveTalking/) | 本地口型引擎、WebRTC 和形象管理 |
| [`video_gen/`](video_gen/) | 导入和制作连续动作素材；额外模型与素材自行准备 |
| [`README-Mac直播指南.md`](README-Mac直播指南.md) | 进阶配置、操作和排障参考 |

## 开源许可

本项目的导播整合与新增代码按 [GNU AGPL v3](LICENSE) 分发。感谢 LiveTalking、gary-ai-live-avatar、cyber-xiaoya-live 和 MLX 生态项目。第三方来源、修改范围和各自的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型权重、肖像、语音和视频素材按各自许可与授权使用。
