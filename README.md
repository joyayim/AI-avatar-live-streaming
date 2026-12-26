<p align="center">
  <img src="docs/assets/avatar-live.svg" width="108" height="108" alt="AI Avatar Live Streaming 项目标志">
</p>

<h1 align="center">AI Avatar Live Streaming</h1>

<p align="center"><strong>Apple Silicon Mac 全本地 AI 数字人直播工作台</strong></p>
<p align="center">从弹幕接收、风控过滤、大模型人设回复、本地克隆语音合成，到 25fps 实时口型动作驱动与 OBS 推流，一站式跑在你的 Mac 上。</p>

<p align="center">
  <a href="#1-准备基础环境"><img src="docs/assets/badge-platform.svg" alt="平台：Apple Silicon"></a>
  <a href="#2-克隆仓库并安装依赖"><img src="docs/assets/badge-python.svg" alt="Python 3.12"></a>
  <a href="#接入-obs-studio-推流"><img src="docs/assets/badge-obs.svg" alt="推流：OBS"></a>
  <a href="LICENSE"><img src="docs/assets/badge-license.svg" alt="许可：AGPL-3.0"></a>
</p>

<p align="center">
  <a href="#实机效果展示">实机效果</a> ·
  <a href="#核心能力与架构">系统架构</a> ·
  <a href="#快速开始从零到开播">详细教程</a> ·
  <a href="#控制台与互动功能">控制台操作</a> ·
  <a href="#接入-obs-studio-推流">OBS 推流</a> ·
  <a href="README-Mac直播指南.md">进阶指南</a> ·
  <a href="#故障排查">故障排查</a>
</p>

---

## 实机效果展示

### 手机竖屏 9:16 直播与弹幕互动实拍

展示同一套本地引擎（`Qwen2.5-3B MLX` + `OmniVoice` + `LiveTalking Wav2Lip`）在 9:16 竖屏直播间中的真实表现：进房挥手欢迎、多人弹幕排队合批回复、送礼插队横幅、违禁引流秒级拦截、双手比心答谢与实时语音字幕同步。

<p align="center">
  <img src="docs/assets/mobile-live-showcase.jpg" width="100%" alt="手机竖屏 9:16 数字人直播弹幕互动实拍：挥手打招呼、送礼插队、风控拦截与比心答谢">
</p>

### 数字人高清竖屏形象 & 在线多评论测试工作台

<table>
  <tr>
    <td width="30%" align="center">
      <img src="docs/assets/avatar-portrait.jpg" width="100%" alt="数字人主播实拍竖屏形象">
      <br><sub><b>竖屏数字人实时画面（WebRTC 25fps）</b></sub>
    </td>
    <td width="70%" align="center">
      <img src="docs/assets/live-console-showcase.jpg" width="100%" alt="AI 数字人直播多观众在线评论互动实测工作台">
      <br><sub><b>多观众在线评论实测：手势说话、排队调度、AI 实时回复与风控拦截</b></sub>
    </td>
  </tr>
</table>

---

## 核心能力与架构

| 模块 | 能力说明 |
| --- | --- |
| **本地实时口型与动作** | 基于 LiveTalking + Wav2Lip 256，在 Apple Silicon MPS 上实时驱动口型，并支持挥手（`wave`）、比心（`heart`）、眨眼（`wink`）、开心笑（`happy`）、害羞浅笑（`shy`）、歪头好奇（`curious`）、说话手势（`talk`）等 7 类动作联动。 |
| **智能弹幕调度与风控** | 毫秒级关键词风控过滤（低俗、引流广告、敏感词、重复刷屏），支持**礼物优先插队**、**多人刷屏公屏合批回复**、进房欢迎、点赞/关注联动以及冷场自动暖场。 |
| **灵活的大模型接入** | 支持 Mac 本地 **MLX**（如 `Qwen2.5-3B-Instruct-4bit`）、本机 **Ollama**，以及 DeepSeek / OpenAI 兼容云端接口；可在控制台实时编辑主播人设 `director/persona.md`。 |
| **多语音引擎与声音克隆** | 支持 macOS 系统 `say`（零配置首测）、在线 `edge-tts`，以及本地 **MLX OmniVoice** 声音克隆，合成失败自动兜底不冷场。 |
| **多端舞台与 OBS 推流** | 提供主播控制台 `/console`、H5 互动测试页 `/static/preview.html`、纯净竖屏舞台 `/stage`、带字幕/弹幕卡片舞台 `/stage?sub=1&cards=1`、抖音横屏舞台及 OBS 透明叠层。 |
| **可选云端渲染（Vidu）** | 支持切换至 Vidu S3 云端数字人渲染（需本机控制台手动确认计费后开播），导播、弹幕与语音仍在 Mac 本地运行。 |

```mermaid
flowchart LR
  DM["B站 / 抖音 / 模拟弹幕"] --> MOD["风控过滤 moderation.json"]
  MOD --> QUEUE["礼物优先 & 公屏合批队列"]
  QUEUE --> LLM["LLM 人设回复<br/>MLX / Ollama / 云端 API"]
  LLM --> TTS["本机 TTS 语音合成<br/>OmniVoice / Edge / say"]
  TTS --> RENDER["数字人渲染引擎<br/>LiveTalking Wav2Lip / Vidu S3"]
  RENDER --> STAGE["WebRTC 舞台 /stage<br/>H5 互动页 /static/preview.html"]
  STAGE --> OBS["OBS Studio 推流至直播平台"]
```

---

## 快速开始（从零到开播）

> **首次体验建议**：先按基础模式（**LiveTalking + macOS 系统语音 `say`**）跑通画面与口播，确认口型和声音正常后，再按需启用本地 MLX 大模型 + OmniVoice 克隆音色或接入 OBS。仅使用 Vidu 云端渲染的读者完成第 2 步安装后，可直接跳到 [进阶指南 · Vidu 云端渲染](README-Mac直播指南.md#vidu-云端渲染)。

### 1. 准备基础环境

- **设备建议**：Apple Silicon Mac（M1/M2/M3/M4 原生终端，建议 16 GB 及以上内存），首次下载依赖与模型需要联网。
- 在 macOS「终端」中依次确认工具安装：

1. 安装命令行开发者工具（已安装会提示跳过）：
   ```bash
   xcode-select --install
   ```
2. 按 [Homebrew 官网](https://brew.sh/) 安装 Homebrew，并按终端末尾提示配置 `brew shellenv`。
3. 重新打开终端，安装 `uv`、`ffmpeg`、`git` 并检查架构：
   ```bash
   brew install uv ffmpeg git
   uname -m
   uv --version
   ffmpeg -version
   git --version
   ```

> **检查点**：`uname -m` 必须输出 `arm64`。如果输出 `x86_64`，请退出 Rosetta 模式，使用原生终端重新安装。

---

### 2. 克隆仓库并安装依赖

```bash
git clone https://github.com/joyayim/AI-avatar-live-streaming.git
cd AI-avatar-live-streaming
```

根据你的需求选择一种安装模式（下文命令默认都在项目根目录执行）：

| 模式 | 命令 | 适用场景 |
| --- | --- | --- |
| **基础版**（推荐首测） | `bash scripts/setup-mac.sh --basic` | 快速验证 LiveTalking 口型 + 系统 `say` / `edge-tts` + 云端或 Ollama 大模型 |
| **本地全栈 MLX 版** | `bash scripts/setup-mac.sh --mlx` | 在 Mac 本地离线运行 `Qwen2.5-3B` 大模型与 `OmniVoice` 语音克隆 |

脚本会自动通过 `uv` 创建两套独立的 Python 3.12 虚拟环境（`LiveTalking/.venv` 与 `director/.venv`），并在首次运行时从 [config.example.json](director/config.example.json) 生成 `director/config.json`（已有配置不会被覆盖）。

> **检查点**：终端提示「依赖安装完成」，且项目根目录下出现 `director/config.json`。

---

### 3. 准备模型权重与数字人形象

仓库仅包含源码与配置模板，口型模型权重与人物形象素材需单独准备：

1. 前往 [LiveTalking 上游模型说明](LiveTalking/README.md#21-下载模型) 下载以下两个文件（假设保存到 `~/Downloads`）：
   - `wav2lip256.pth`（256 分辨率口型权重）
   - `wav2lip256_avatar1.tar.gz`（预处理好的示例数字人形象）
2. 将权重和形象放入对应目录：
   ```bash
   mkdir -p LiveTalking/models LiveTalking/data/avatars
   cp "$HOME/Downloads/wav2lip256.pth" LiveTalking/models/wav2lip.pth
   tar -xzf "$HOME/Downloads/wav2lip256_avatar1.tar.gz" -C LiveTalking/data/avatars
   ls -lh LiveTalking/models/wav2lip.pth
   ls LiveTalking/data/avatars/wav2lip256_avatar1
   ```

> **检查点**：
> - 权重路径必须为 `LiveTalking/models/wav2lip.pth`。
> - 形象目录下必须直接包含 `full_imgs/`、`face_imgs/` 和 `coords.pkl`（不要多套一层同名文件夹）。
> - 想用自己的视频制作专属数字人或导入挥手/比心/眨眼等 7 套动作库，参见 [进阶指南 · 自定义形象与动作](README-Mac直播指南.md#自定义形象与动作) 与 [连续动作生成工具](video_gen/README.md)。

---

### 4. 修改配置并一键启动

用编辑器打开 `director/config.json`，按你的使用方式核对关键字段（保留其余默认字段与合法 JSON 格式）：

| 字段 | 基础首测配置（最快跑通） | 全本地 MLX 配置（离线全自动） |
| --- | --- | --- |
| `renderer.provider` | `"livetalking"` | `"livetalking"` |
| `livetalking.avatar_id` | `"wav2lip256_avatar1"`（或自定义 ID） | 你的形象 ID |
| `tts.provider` | `"say"`（或 `"edge"`） | `"mlx"`（OmniVoice） |
| `llm.base_url` | `""`（先测口播可留空） | `"http://127.0.0.1:11435/v1"` |
| `llm.model` | `""` | `"mlx-community/Qwen2.5-3B-Instruct-4bit"` |
| `llm.api_key` | `""` | `"local-mlx"` |

保存配置后，在根目录运行一键启动脚本（或直接在 Finder 中双击 [启动-数字人直播-Mac.command](启动-数字人直播-Mac.command)）：

```bash
./启动-数字人直播-Mac.command
```

终端会依次拉起 LiveTalking（`:8010`）、本地 MLX LLM（若配置了 `:11435`）与导播服务（`:8795`），就绪后自动打开主播控制台。

#### 全部本地 Web 页面入口

| 页面 | 本机地址 | 用途 |
| --- | --- | --- |
| **主播控制台** | `http://127.0.0.1:8795/console` | 开播/下播、直接口播、动作表情、LLM/人设/音色设置、队列与运行日志 |
| **H5 弹幕互动预览** | `http://127.0.0.1:8795/static/preview.html` | 左侧实时竖屏画面 + 右侧模拟观众公屏、快捷动作、送花与进房测试 |
| **竖屏舞台（纯净画面）** | `http://127.0.0.1:8795/stage` | 纯净真人感直播画面（默认隐藏字幕与卡片） |
| **竖屏舞台（带字幕与卡片）** | `http://127.0.0.1:8795/stage?sub=1&cards=1` | 显示实时语音字幕、当前回复弹幕卡、排队列表与 AI 标识 |
| **抖音横屏舞台** | `http://127.0.0.1:8795/stage?layout=douyin` | `1296 × 1080` 横屏布局舞台 |
| **形象管理台** | `http://127.0.0.1:8010/avatars.html` | 在浏览器中上传视频在线生成新的 Wav2Lip 形象 |

---

### 5. 完成首次口播与弹幕测试

1. 打开 `http://127.0.0.1:8795/stage?sub=1`（或在控制台顶部点 **「竖屏舞台」**），点击页面中央的 **「点击开启画面和声音」**，等待数字人画面出现。
2. 回到主播控制台 `http://127.0.0.1:8795/console`，在 **「即时口播 & 语音热机」** 输入 `大家好，欢迎来到我的直播间！`，点击 **「直接播报（TTS + 嘴型）」**。
3. 确认听到声音、看到字幕并且数字人嘴部自然随语音运动。
4. 想体验完整在线弹幕互动，可直接打开 `http://127.0.0.1:8795/static/preview.html`，发送普通聊天、点击「挥挥手 / 比个心 / 模拟送花 / 模拟进房」，或开启「模拟观众」观察多人公屏合批回复与风控拦截。

> [!TIP]
> 浏览器舞台页负责与 LiveTalking 建立 WebRTC 音视频连接；如果一个舞台页都没打开，直接口播在日志中会显示「空跑」。首测建议只保留一个舞台页以获得最流畅的 25fps 帧率。

---

## 控制台与互动功能

### 配置大模型与自动回复

支持任意 OpenAI 兼容接口，可在控制台 **「大模型（LLM）与人设」** 中填写并保存：

| 方案 | Base URL | 模型名示例 | API Key |
| --- | --- | --- | --- |
| **本地 MLX** | `http://127.0.0.1:11435/v1` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | `local-mlx`（占位） |
| **本机 Ollama** | `http://127.0.0.1:11434/v1` | `qwen2.5:7b`（以 `ollama list` 为准） | `ollama`（占位） |
| **DeepSeek / 云端 API** | `https://api.deepseek.com/v1` | 服务商开通的模型名 | 你的 API Key |

- 点击控制台 **「开播」** 启动自动弹幕调度器；队列遵循 [moderation.json](director/moderation.json) 过滤规则与 `gift_first_fifo`（礼物优先插队）策略。
- 常用操作位置速查：

| 想做什么 | 操作位置 |
| --- | --- |
| 临时口播指定台词 | **即时口播 & 语音热机 → 直接播报（TTS + 嘴型）** |
| 让大模型临场发挥一句 | **即时口播 & 语音热机 → 以助理对话（走 LLM）** |
| 立即打断当前说话 / 清空上下文 | **开播与场控 → 打断说话 / 立即下一条 / 清空记忆** |
| 修改主播性格、口癖与边界 | **大模型（LLM）与人设 → 编辑人设 `persona.md` → 保存人设** |
| 切换语音引擎或克隆自己的声音 | **即时口播 & 语音热机 → 语音引擎 / 克隆音色**（见 [进阶指南](README-Mac直播指南.md#语音与克隆音色)） |

### 接入真实平台弹幕

- **B 站**：在控制台填写 **「B站直播间号」**，点击 **「连接B站弹幕」** 即可实时接收弹幕、礼物、进房、点赞与关注事件。
- **抖音 / 通用接口**：支持通过 `POST http://127.0.0.1:8795/api/danmaku` 推送任意平台弹幕，或使用内置转发工具 `director/tools/douyin_relay.py`，详见 [进阶指南 · 平台弹幕与通用接口](README-Mac直播指南.md#平台弹幕与通用接口)。

---

## 接入 OBS Studio 推流

完成本机音画验证后，在 Mac 安装 [OBS Studio](https://obsproject.com/)：

1. 新建场景，在 **「设置 → 视频」** 将画布分辨率设为目标布局尺寸。
2. 在 **「来源」** 点击 **`+` →「浏览器」**，填入下表对应 URL 与宽高。
3. 对包含数字人画面的浏览器源勾选 **「通过 OBS 控制音频」**，取消勾选「不可见时关闭源」。
4. 先在控制台口播一句确认 OBS 混音器有电平，录一小段回放检查音画同步后，再在 OBS 点击 **「开始直播」** 推流至目标平台。

| 布局 | 宽 × 高 | OBS 浏览器源 URL |
| --- | --- | --- |
| **完整竖屏舞台**（推荐） | `1080 × 1920` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all` |
| **完整竖屏舞台（含字幕卡片）** | `1080 × 1920` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all&sub=1&cards=1` |
| **抖音横屏舞台** | `1296 × 1080` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all&layout=douyin` |
| **仅数字人画面层** | `1080 × 1920` | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=avatar` |
| **竖屏透明弹幕文字层** | `1080 × 1920` | `http://127.0.0.1:8795/stage?overlay=1` |
| **抖音横屏透明文字层** | `1296 × 1080` | `http://127.0.0.1:8795/stage?overlay=1&layout=douyin` |

> 使用 OBS WebSocket 自动建场景见 [进阶指南 · OBS WebSocket](README-Mac直播指南.md#用-obs-websocket-建场景)；Mac 跑导播 + Windows 虚拟机 OBS / 哔哩哔哩直播姬见 [进阶指南 · Parallels 接入](README-Mac直播指南.md#parallels-与直播姬)。

---

## 日常启停与更新

- **开播前**：双击启动脚本 → 打开舞台并口播一句热机 → 确认 OBS 画面与混音器电平 → 开启导播自动回复 → 在 OBS 开始推流。
- **下播后**：先停止 OBS 推流 → 点击控制台「下播」（Vidu 模式确认计费会话已关闭）→ 在启动脚本终端按 `Ctrl+C` 停止所有本地服务。
- **更新代码**：先停止服务，执行 `git pull --ff-only`，然后按原模式重跑 `bash scripts/setup-mac.sh --basic` 或 `--mlx`（脚本会保留你本地的 `director/config.json` 与个人素材）。

---

## 故障排查

| 常见问题 | 排查方向 |
| --- | --- |
| 启动提示缺少 `.venv/bin/python` | 确认已在项目根目录运行过 `bash scripts/setup-mac.sh`；找不到 `uv` 或 `ffmpeg` 时检查 Homebrew 的 `PATH`。 |
| `git` 提示未接受 Xcode 许可 | 运行 `sudo xcodebuild -license` 按提示同意协议，或使用 Homebrew 安装的 `git`。 |
| 权重缺失、形象不完整或尺寸报错 | 检查 `LiveTalking/models/wav2lip.pth` 与形象目录下的 `coords.pkl`、`full_imgs/`、`face_imgs/`，生成自定义形象时需保留 `--img_size 256`。 |
| 日志提示「空跑」或舞台无画面 | 打开 `/stage` 并点击「点击开启画面和声音」，检查 `curl http://127.0.0.1:8795/api/health` 中的 `renderer_ready`。 |
| 有画面但没声音 | 检查浏览器标签页是否静音、Mac 系统输出设备及控制台 TTS 日志；OBS 需勾选浏览器源的「通过 OBS 控制音频」。 |
| 直接口播正常但弹幕不回复 | 确认控制台已点「开播」、LLM 连通正常且弹幕未被 [moderation.json](director/moderation.json) 拦截，查看队列与执行日志。 |
| 首次启动偏慢或口型卡顿 | 首次运行 MLX 模型会从 Hugging Face 下载权重，查看 `director/logs/` 日志；同时关闭多余的舞台预览标签页减少重复推理。 |
| 更换形象后画面未生效 | 修改 `director/config.json` 的 `livetalking.avatar_id` 后，需重启 LiveTalking 进程再刷新舞台页。 |

快速自检命令：

```bash
curl http://127.0.0.1:8795/api/health
tail -n 80 director/logs/director.log
```

更多接口文档、端口诊断与进阶玩法请阅读 [Mac 数字人直播进阶指南](README-Mac直播指南.md)。

---

## 项目结构

```text
AI-avatar-live-streaming/
├── 启动-数字人直播-Mac.command     # Mac 一键配置驱动启动器（LiveTalking + MLX LLM + Director）
├── scripts/
│   └── setup-mac.sh                # 一键安装 Python 3.12 虚拟环境与依赖（--basic / --mlx）
├── director/                       # 导播核心服务（默认端口 8795）
│   ├── server.py                   # HTTP / SSE / WebRTC 代理入口
│   ├── live/                       # 弹幕路由、风控过滤、队列调度、LLM、TTS、B站采集与渲染适配器
│   ├── static/                     # console.html（控制台）、stage.html（舞台）、preview.html（H5 互动页）
│   ├── tools/                      # B站/抖音转发脚本、OBS WebSocket 场景自动构建工具
│   ├── tests/                      # 导播逻辑与接口单元测试
│   ├── config.example.json         # 配置模板（运行后生成本地 config.json，已 gitignore）
│   ├── moderation.json             # 弹幕风控过滤词库与防刷屏规则
│   └── persona.md                  # 主播人设提示词
├── LiveTalking/                    # 本地口型与 WebRTC 实时推流引擎（默认端口 8010）
├── video_gen/                      # 连续视频动作素材生成与导入脚本
├── docs/assets/                    # 项目图标、徽章与实拍展示图
├── README-Mac直播指南.md            # 进阶配置、声音克隆、自定义动作、OBS 与 Vidu 指南
├── THIRD_PARTY_NOTICES.md          # 第三方开源组件说明与许可声明
└── LICENSE                         # GNU AGPL v3 开源协议
```

## 开源许可

本项目的导播整合与新增代码按 [GNU AGPL v3](LICENSE) 分发。感谢 LiveTalking、gary-ai-live-avatar、cyber-xiaoya-live 和 MLX 生态项目。第三方来源、修改范围与各自许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。模型权重、肖像、语音与视频素材请按各自许可与合法授权使用。
