# AI Avatar Live Streaming

面向 **Apple Silicon Mac** 的 AI 数字人直播工作台：文字或直播弹幕 → 大模型回复 → 语音合成 → 数字人渲染 → 浏览器舞台 → OBS。支持本地 LiveTalking/Wav2Lip，也支持 Vidu S3 云端实时渲染。

本仓库整合了经过 Mac 适配的 LiveTalking 与导播服务，提供主播控制台、模拟弹幕、B 站弹幕连接、礼物优先队列、声音克隆和 OBS 分层舞台。示例配置默认使用 **PyTorch MPS + Wav2Lip 256 + MLX 本地大模型 + OmniVoice**；Vidu 用户可切换渲染器，保留 Mac 上的聊天模型和语音合成。也可让 Parallels Windows 虚拟机中的 OBS 将画面与音频接入哔哩哔哩直播姬。

**先完成第 1～6 步，即可让数字人说出第一句话。** 仓库只提供代码与示例配置；模型权重、真人视频、生成的形象、克隆录音、虚拟环境和个人密钥需要在本机准备，不会随 GitHub 仓库下载。

## 目录

- [1. 准备 Mac 环境](#1-准备-mac-环境)
- [2. 下载项目](#2-下载项目)
- [3. 安装两个独立的 Python 环境](#3-安装两个独立的-python-环境)
- [4. 准备口型模型与示例形象](#4-准备口型模型与示例形象)
- [5. 检查配置并启动服务](#5-检查配置并启动服务)
- [6. 第一次播报与模拟弹幕](#6-第一次播报与模拟弹幕)
- [7. 选择本地或云端大模型](#7-选择本地或云端大模型)
- [8. 切换语音与克隆自己的声音](#8-切换语音与克隆自己的声音)
- [9. 制作自己的数字人和衣柜](#9-制作自己的数字人和衣柜)
- [10. 接入真实直播间弹幕](#10-接入真实直播间弹幕)
- [11. 添加 OBS 直播画面](#11-添加-obs-直播画面)
- [12. 日常启动停止与更新](#12-日常启动停止与更新)
- [13. 常见问题](#13-常见问题)
- [14. 项目结构与接口](#14-项目结构与接口)
- [15. 上游项目与许可](#15-上游项目与许可)

## 1. 准备 Mac 环境

### 1.1 硬件与软件

| 项目 | 要求或建议 |
| --- | --- |
| 电脑 | Apple Silicon Mac；本教程使用 arm64 环境 |
| 内存 | 建议 16 GB 或以上；同时运行本地 LLM、TTS、口型和 OBS 时，更多内存更从容 |
| 系统 | 可运行当前 MLX、PyTorch MPS 的 macOS；建议先更新系统 |
| Python | 安装脚本通过 uv 管理 Python 3.12 |
| 浏览器 | 建议先用 Chrome 验证 WebRTC 与声音播放 |
| OBS | 可在 Mac 安装；使用 Parallels 直播姬时，OBS 安装在 Windows 虚拟机 |
| 网络 | 安装依赖、首次下载模型、云端 LLM、Edge TTS 和真实平台弹幕需要联网 |

默认流程针对 Apple Silicon，**不需要 NVIDIA 显卡、CUDA 或 Docker**。Intel Mac、Windows 和 Linux 不在本教程的安装验证范围内。

本地模型全部缓存后，本地 LLM、MLX TTS 和口型渲染可以在本机运行；直播平台和在线服务仍需联网。模型下载时间、首次编译时间和运行速度取决于电脑及网络，请以终端日志为准。

### 1.2 安装命令行工具与 Homebrew

打开 macOS「终端」，执行：

```bash
xcode-select --install
```

如果提示已安装，可以继续。如果 `git` 或其他开发工具提示未同意 Xcode 许可，先打开 Xcode 完成首次初始化，或在终端运行 `sudo xcodebuild -license`，阅读并按提示接受后再继续。

尚未安装 Homebrew 时，按照 [Homebrew 官方安装说明](https://brew.sh/) 安装，并完成安装结束时提示的 `brew shellenv` 配置。重新打开终端后安装本项目使用的工具：

```bash
brew install uv ffmpeg git
```

检查结果：

```bash
uname -m
uv --version
ffmpeg -version
git --version
```

`uname -m` 应为 `arm64`。如果是 `x86_64`，检查终端是否通过 Rosetta 启动，改用原生终端后重新创建虚拟环境。

## 2. 下载项目

在你想保存代码的位置执行：

```bash
git clone https://github.com/joyayim/AI-avatar-live-streaming.git
cd AI-avatar-live-streaming
```

之后没有特别说明的命令，都在这个项目根目录执行。路径中有空格或中文时，手动 `cd` 请加双引号，例如：

```bash
cd "/你的保存位置/AI-avatar-live-streaming"
```

也可以通过 GitHub 的 **Code → Download ZIP** 下载并解压，然后在终端进入解压后的根目录。ZIP 方式不能直接使用后文的 `git pull` 更新。

## 3. 安装两个独立的 Python 环境

### 3.1 推荐：执行安装脚本

```bash
bash scripts/setup-mac.sh
```

脚本创建两套独立环境并安装依赖：

- `LiveTalking/.venv`：PyTorch、Wav2Lip、WebRTC 等口型与视频依赖。
- `director/.venv`：导播、弹幕、TTS、MLX LLM 等依赖。

它还会准备本地配置；已有的 `director/config.json` 不会被覆盖。安装脚本会创建 LiveTalking 和导播两套环境。使用本地渲染器需要完成第 4 步的权重与形象准备；使用 Vidu 时不需要下载本地 Wav2Lip 权重或 LiveTalking 形象。

### 3.2 可选：先用系统语音做轻量测试

如果暂时不需要 MLX 本地大模型和语音模型：

```bash
bash scripts/setup-mac.sh --basic
```

然后编辑 `director/config.json`：

1. 把 `tts.provider` 改为 `"say"`。
2. 如果只想测试直接播报，把 `llm.base_url` 和 `llm.model` 改为空字符串。
3. 如果想自动聊天，改为第 7 步的云端或 Ollama 配置。

`--basic` 只控制安装哪些依赖，不会替你更改现有配置。保留默认的本地 MLX 地址但没有安装 MLX 依赖，会导致本地 LLM 无法启动。后续需要 MLX 时，重新执行不带 `--basic` 的安装命令即可。

### 3.3 可选：手动安装

需要排查安装过程时，可以逐条执行与脚本相同的核心步骤：

```bash
uv python install 3.12
uv venv --python 3.12 LiveTalking/.venv
uv venv --python 3.12 director/.venv

uv pip install --python LiveTalking/.venv/bin/python -r LiveTalking/requirements-mac.txt
uv pip install --python director/.venv/bin/python -r director/requirements-mlx.txt
```

轻量模式最后一条改为：

```bash
uv pip install --python director/.venv/bin/python -r director/requirements.txt
```

如果 `director/config.json` 尚不存在，复制示例：

```bash
cp director/config.example.json director/config.json
```

**只在文件不存在时执行复制命令**，避免覆盖自己已经填写的配置。日常运行不需要 `source activate`；启动脚本会直接调用对应环境里的 Python。

检查 PyTorch 能否使用 MPS：

```bash
LiveTalking/.venv/bin/python -c "import torch; print('torch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

正常的 Apple Silicon 环境应显示 `MPS available: True`。不要照搬上游 Linux README 的 CUDA 安装命令；本项目的 Mac 依赖入口为 `LiveTalking/requirements-mac.txt`。

## 4. 准备口型模型与示例形象

本节只适用于 `renderer.provider` 为 `livetalking` 的本地渲染器。使用 Vidu 时可跳过本节，按第 5.1 节配置 Vidu。

### 4.1 下载上游资源

按 [LiveTalking 的模型下载说明](https://github.com/lipku/LiveTalking#21-下载模型) 获取以下两项；下载入口也保留在 [本仓库内的上游说明](LiveTalking/README.md)：

1. `wav2lip256.pth`：256 分辨率的 Wav2Lip 权重。
2. `wav2lip256_avatar1.tar.gz`：与默认示例 ID 对应的形象数据包。

上游资源入口：

- [Google Drive 模型目录](https://drive.google.com/drive/folders/1FOC_MD6wdogyyX_7V1d4NDIO7P9NlSAJ?usp=sharing)
- [夸克网盘模型目录](https://pan.quark.cn/s/83a750323ef0)

下载后的模型、形象包和源视频不包含在 Git 仓库中。使用、展示或商业部署前，请分别确认所用权重与人物素材的许可和授权范围。

### 4.2 放置模型权重

创建目录，把下载的 **`wav2lip256.pth` 重命名为 `wav2lip.pth`** 后放进去：

```bash
mkdir -p LiveTalking/models LiveTalking/data/avatars
cp "$HOME/Downloads/wav2lip256.pth" LiveTalking/models/wav2lip.pth
```

如果下载位置不同，请替换源路径。当前默认 Wav2Lip 启动流程按 **256** 进行预热，请使用匹配的 256 权重与 256 人脸数据。

### 4.3 解压示例形象

```bash
tar -xzf "$HOME/Downloads/wav2lip256_avatar1.tar.gz" -C LiveTalking/data/avatars
```

解压后应是以下结构，重点检查不要多套一层同名目录：

```text
LiveTalking/
├── models/
│   └── wav2lip.pth
└── data/
    └── avatars/
        └── wav2lip256_avatar1/
            ├── full_imgs/
            ├── face_imgs/
            └── coords.pkl
```

检查必需文件：

```bash
ls -lh LiveTalking/models/wav2lip.pth
ls LiveTalking/data/avatars/wav2lip256_avatar1
```

如果不使用示例形象，可以直接按照第 9.1 节用自己的视频离线生成形象，再在配置中填写生成的 ID。**首次启动前必须已有一个完整形象**，因为 LiveTalking 启动时会加载它。

## 5. 检查配置并启动服务

### 5.1 检查默认配置

首次安装时，`director/config.json` 从示例配置创建，默认使用本地 LiveTalking。确认 `livetalking.avatar_id` 与本机文件夹名一致。使用示例形象时：

```json
"livetalking": {
  "url": "http://127.0.0.1:8010",
  "avatar_id": "wav2lip256_avatar1"
}
```

上面是配置中的一个字段示例，不是完整配置文件，请只替换对应部分，并保留合法的 JSON 逗号与双引号。

`director/config.example.json` 默认选本地 `renderer.provider: "livetalking"`。切换到 Vidu 时，将该值改为 `"vidu"`，然后在 `vidu` 配置中填写 Vidu 提供的 `avatar_id`。API Key 放在本机 `~/.config/vidu/api_key`，或通过 `VIDU_API_KEY` 环境变量提供；不要把密钥写进配置文件或提交到 Git。Vidu 模式不需要本地 Wav2Lip 权重或本地人物素材，但仍使用 Mac 上的 LLM 和 TTS。详细接线见 [Vidu 与 Parallels OBS/直播姬](#114-vidu-与-parallels-obs直播姬)。

默认使用的本地模型为：

| 功能 | 默认模型 | 加载方式 |
| --- | --- | --- |
| 自动回复 | `mlx-community/Qwen2.5-3B-Instruct-4bit` | 本地 MLX 服务；启动时按需下载 |
| 本地语音 | `mlx-community/OmniVoice-bfloat16` | 导播进程加载；首次按需下载 |
| 实时口型/数字人画面 | 本地模式：`LiveTalking/models/wav2lip.pth`；Vidu 模式：Vidu `avatar_id` | 按所选渲染器配置 |

MLX 模型通常缓存到 `~/.cache/huggingface/hub`；如果设置了 Hugging Face 缓存相关环境变量，实际位置会随之变化。首次下载可能明显慢于服务启动，可先手动下载两个模型：

```bash
director/.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/Qwen2.5-3B-Instruct-4bit")
snapshot_download("mlx-community/OmniVoice-bfloat16")
PY
```

这一步只适用于已安装完整 MLX 依赖的环境。下载失败时先看错误里的网络、磁盘空间或模型权限信息；不要反复删除已经完成的缓存。

一键启动器默认使用 Hugging Face 官方端点，并保留你已有的 `HF_ENDPOINT` 设置。需要明确指定下载端点时，在同一个终端先执行以下命令，再进行预下载或启动：

```bash
export HF_ENDPOINT=https://huggingface.co
```

### 5.2 启动

```bash
chmod +x 启动-数字人直播-Mac.command
./启动-数字人直播-Mac.command
```

也可以在 Finder 中双击 `启动-数字人直播-Mac.command`。首次运行遇到 macOS 提示时，可按系统提供的方式允许打开；终端方式通常更方便查看完整错误。

启动流程：

1. 读取本地配置；本地渲染器会加载指定形象并启动 LiveTalking，Vidu 模式会跳过本地口型服务。
2. 配置指向本机 `11435` 的 MLX LLM 时，启动相应大模型服务；云端和 Ollama 地址由你自行提供。
3. 启动导播服务，加载语音引擎，自动打开主播控制台。

启动后的本机地址：

| 页面或服务 | 地址 | 用途 |
| --- | --- | --- |
| 主播控制台 | <http://127.0.0.1:8795/console> | 开播、直接说话、弹幕、语音与人设 |
| 竖屏舞台 | <http://127.0.0.1:8795/stage> | 预览数字人画面和声音 |
| 抖音横屏舞台 | <http://127.0.0.1:8795/stage?layout=douyin> | 横屏布局预览 |
| 形象管理 | <http://127.0.0.1:8010/avatars.html> | 创建和管理形象 |
| 导播健康检查 | <http://127.0.0.1:8795/api/health> | 渲染器、TTS 与 B 站状态 |
| 本地 MLX LLM | <http://127.0.0.1:11435/v1/models> | 仅使用默认本地 LLM 时存在 |

先保持默认本机使用方式。控制接口没有账号登录流程，不要直接把它们映射到公网。

## 6. 第一次播报与模拟弹幕

### 6.1 让数字人说出第一句话

本地 LiveTalking 模式：打开控制台和舞台页，在浏览器中授权播放声音，然后用「即时口播」测试画面、语音和口型。

Vidu 模式：先完成第 5.1 节的 API Key 和 `avatar_id` 配置。OBS 的 Vidu 舞台源应先在运行中，再从 Mac 本机控制台点击「开播」并确认费用；导播会创建计费会话，OBS 舞台随后自动接入 RTC。收到数字人画面并确认音画正常后，再使用即时口播或自动回复。点击「下播」结束 Vidu 会话。每次会话按服务当前计价规则收费，开始前以 Vidu 控制台显示的价格和条款为准。

直接播报只经过 TTS 和口型渲染，**无需 LLM API Key**。如果 MLX 语音还未下载完成，可以先在「语音引擎」切换 `say`，验证整条音视频链路。

舞台页面负责建立 WebRTC 会话。只打开控制台时，日志可能显示「空跑」，这时并没有可接收音频的舞台会话。浏览器预览和 OBS 可以建立不同会话，首次测试先只开一个舞台页面，减少同时渲染的负载。

### 6.2 测试自动聊天

1. 完成第 7 步，确认大模型地址、模型名与密钥已经配置。
2. 点击 **「开播」**，启用导播的自动调度。
3. 在 **「模拟弹幕 & 调度规则」** 输入昵称和内容，例如 `你好，今天聊点什么？`。
4. 点击 **「发送弹幕」**，观察队列、LLM 回复和舞台字幕。
5. 把礼物值设为大于 `0` 再测试一次，观察礼物优先调度。

这里的 **「开播」会启动导播自动回复和队列**。Vidu 模式还会创建按时长计费的渲染会话，并等待舞台接入；本项目不会替你在 B 站或抖音发起公网推流。向直播平台推流需另行在 OBS 或直播伴侣中操作。

控制按钮：

- **下播**：停止导播自动调度。
- **打断说话**：停止当前正在输出的语音。
- **立即下一条**：让调度器处理下一条队列消息。
- **清空记忆**：清除当前 LLM 对话上下文。

## 7. 选择本地或云端大模型

在控制台 **「大模型（LLM）与人设」** 修改配置并点击 **「保存配置」**。它使用兼容 OpenAI 的聊天接口，地址一般应包含 `/v1`。

### 7.1 默认：MLX 本地大模型

| 配置项 | 内容 |
| --- | --- |
| Base URL | `http://127.0.0.1:11435/v1` |
| Model | `mlx-community/Qwen2.5-3B-Instruct-4bit` |
| API Key | `local-mlx`，本地占位值 |

使用完整安装并保留默认配置时，启动脚本会负责启动这个服务。修改 `llm.model` 后请重新启动整套服务，让后台加载对应模型；选择更大的模型前需考虑内存占用。

验证本地服务：

```bash
curl http://127.0.0.1:11435/v1/models
```

### 7.2 DeepSeek 或其他云端接口

控制台提供 **「填入 DeepSeek」** 快捷按钮。也可以填写：

| 配置项 | DeepSeek 示例 |
| --- | --- |
| Base URL | `https://api.deepseek.com/v1` |
| Model | `deepseek-chat`；实际填你账号当前可用的模型名 |
| API Key | 你自己的服务商密钥 |

点击保存后，在「即时口播」点击 **「以助理对话（走 LLM）」** 测试。云端接口需要网络和服务商账号，是否计费由服务商决定。

API Key 会保存在本机 `director/config.json`，这个文件已在 Git 忽略规则中。也可在 JSON 中把 `llm.api_key` 留空，通过当前终端提供环境变量：

```bash
read -s "LLM_API_KEY?请输入 LLM API Key："
export LLM_API_KEY
./启动-数字人直播-Mac.command
```

上面的 `read` 写法适用于 macOS 默认 zsh。代码读取密钥的顺序为 `llm.api_key` → `llm.key_file` 指定的本地文件 → `LLM_API_KEY`，因此使用环境变量时应清空配置里的占位密钥。

### 7.3 Ollama

先安装并启动 [Ollama](https://ollama.com/)，再在它自己的终端中准备模型，例如：

```bash
ollama pull qwen2.5:7b
```

在本项目控制台点击 **「填入本机 Ollama」**，或填写：

| 配置项 | 内容 |
| --- | --- |
| Base URL | `http://127.0.0.1:11434/v1` |
| Model | `qwen2.5:7b`；须与 `ollama list` 中的名称一致 |
| API Key | `ollama`，本地占位值 |

本项目启动脚本不管理 Ollama 进程。使用云端或 Ollama 时，建议先保存配置，再停止并重新启动本项目，避免此前启动的 MLX 服务继续占用内存。

### 7.4 修改主播人设

点击控制台 **「编辑人设 persona.md」**，修改姓名、说话方式、话题与边界，保存即可。也可以直接编辑 `director/persona.md`。

当前人设倾向于短句、口语和少量上下文。长篇回复会增加 LLM、TTS 与排队等待时间，直播场景建议先保持每次 1～2 句话。

## 8. 切换语音与克隆自己的声音

### 8.1 三种语音引擎

| 引擎 | 适合什么情况 | 需要什么 |
| --- | --- | --- |
| `mlx` | 本地语音、声音克隆 | Apple Silicon、MLX 依赖和 OmniVoice 模型 |
| `edge` | 快速使用在线中文音色 | `edge-tts` 与网络 |
| `say` | 首次连通测试、故障兜底 | macOS 已安装的系统音色 |

控制台的「语音引擎」可以热切换。默认 Edge 音色是 `zh-CN-XiaoxiaoNeural`，系统音色是 `Tingting`，对应配置字段是 `tts.edge_voice` 和 `tts.say_voice`。

查看本机可用系统音色：

```bash
say -v '?'
```

如果没有 `Tingting`，在 macOS 的语音设置中下载中文音色，或把 `say_voice` 改为列表中已有的名称。MLX 或 Edge 合成失败时，导播会尝试退回系统 `say`；所以听到系统音色时，还应查看控制台里的 TTS 错误信息。

### 8.2 准备克隆参考录音

1. 录制自己或已获授权的人的清晰语音，建议约 10～20 秒，单人、少噪声、无背景音乐。
2. 创建目录：

   ```bash
   mkdir -p director/voices/myvoice
   ```

3. 把录音放为 `director/voices/myvoice/ref.wav`。如果原文件是其他格式，可以转换：

   ```bash
   ffmpeg -i "$HOME/Downloads/my-recording.m4a" -ac 1 -ar 24000 director/voices/myvoice/ref.wav
   ```

4. 创建 `director/voices/myvoice/mlx.json`，完整内容如下：

   ```json
   {
     "label": "我的声音",
     "ref_audio": "ref.wav",
     "ref_text": "把参考录音中实际说出的内容逐字填写在这里。"
   }
   ```

5. 刷新控制台，选择 `mlx`，再在「克隆音色」中选择「我的声音」。
6. 用几句不同的短句测试；如未出现音色，检查文件路径、JSON 格式，并重新启动导播。

`ref_audio` 使用相对于 `mlx.json` 所在目录的路径。默认 `tts.mlx_num_steps` 为 `32`，建议先保持这个值。当前实现没有通用的 `mlx_instruct` 风格指令入口，不要依靠添加这个字段改变音色。

个人参考录音和音色目录不会上传 GitHub。**克隆录音不是随代码发布的公共测试素材**；更换电脑时需要自行安全迁移。

## 9. 制作自己的数字人和衣柜

### 9.1 首次启动前：从视频离线生成

准备一段正面单人、光线稳定、脸部清晰、嘴部闭合或轻微自然活动的视频。先使用短片段验证，避免一次拆出大量帧占用内存和磁盘。

例如，从原视频取 10 秒并规范为 25 FPS：

```bash
mkdir -p LiveTalking/data/input
ffmpeg -i "$HOME/Movies/my-avatar.mp4" -t 10 -an -vf "fps=25,scale=720:-2" LiveTalking/data/input/my-avatar-25fps.mp4
```

进入 LiveTalking 目录执行生成命令：

```bash
cd LiveTalking
PYTHONPATH=. .venv/bin/python avatars/wav2lip/genavatar.py \
  --video_path data/input/my-avatar-25fps.mp4 \
  --avatar_id my_avatar \
  --img_size 256 \
  --face_det_batch_size 4
cd ..
```

**`--img_size 256` 不要省略**，CLI 的历史默认值是 96，与本项目默认使用的 256 权重不匹配。人脸检测在当前脚本中使用 CPU 或 CUDA，Mac 上这一步通常在 CPU 上执行；生成比实时播放慢不代表 MPS 推理失效。

第一次人脸检测可能自动下载 S3FD 检测权重。下载错误时，可从脚本指定的 [S3FD 原始权重地址](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth) 获取，并放置为：

```text
LiveTalking/avatars/wav2lip/face_detection/detection/sfd/s3fd.pth
```

生成完成后，确认 `LiveTalking/data/avatars/my_avatar/` 包含 `full_imgs`、`face_imgs` 和 `coords.pkl`，再把 `director/config.json` 的 `livetalking.avatar_id` 改为 `"my_avatar"` 并启动服务。

### 9.2 已经启动后：通过形象管理页创建

1. 打开 <http://127.0.0.1:8010/avatars.html>。
2. 创建形象，模型选择 `wav2lip`，填写新的 ID，上传视频。
3. 确认生成的人脸尺寸为 `256`，等待任务成功。
4. 把 `director/config.json` 的 `livetalking.avatar_id` 改为新 ID。
5. 停止整套服务后重新启动，刷新舞台。

不要在只有源视频、尚未生成数据时把它设为默认形象，否则 LiveTalking 会因为找不到形象数据而启动失败。

### 9.3 衣柜与动作表情

衣柜会切换**提前生成的不同形象**。例如先生成 `my_hoodie` 与 `my_suit` 两个 ID，再在配置中填写：

```json
"wardrobe": {
  "卫衣": "my_hoodie",
  "西装": "my_suit"
}
```

重启后，控制台会显示衣柜入口，规则也可识别相应的换装弹幕。每个 ID 都必须有完整的帧与坐标数据；这里不包含任意文本即时生成服装的模型。

表情和上半身动作依赖形象帧库：Wav2Lip 只重绘嘴部，其余画面取自输入视频的连续帧。因此，静态照片或几乎不动的素材只能得到口型变化；“挥手”“比心”等文字标签本身不会生成手臂动作。

静态表情库可使用以下目录结构：

```text
data/avatars/my_avatar/expressions/happy/
├── full_imgs/
├── face_imgs/
└── coords.pkl
```

其他动作名称与 `director/config.json` 的 `actions[].expression` 对应。要让手臂、肩膀和头部在说话时自然活动，请给**同一个形象**准备短的连续动作视频，保持机位、构图、衣服、光线一致，让手和肩膀留在画面内，并避免手挡住脸。使用有授权的本人或角色视频；参考照片只能用于构图和气质，不能提供动作帧。

先将原视频整理为 25 FPS、约 4～8 秒的片段：

```bash
mkdir -p LiveTalking/data/input
ffmpeg -i "$HOME/Movies/my-avatar-wave.mp4" -t 8 -an \
  -vf "fps=25,scale=720:-2" LiveTalking/data/input/my-avatar-wave.mp4
```

然后把它导入对应动作库。以挥手为例：

```bash
LiveTalking/.venv/bin/python LiveTalking/avatars/wav2lip/genmotion.py \
  --video LiveTalking/data/input/my-avatar-wave.mp4 \
  --avatar-id my_avatar --action wave --img-size 256 --face-det-batch-size 4 \
  --shared-rest-pose --playback once
```

可为 `happy`、`shy`、`curious`、`heart`、`wink` 等已配置的动作分别导入视频；需要更自然的常态说话/待机时，也可导入轻微呼吸、点头的 `neutral` 片段。生成结果写入 `LiveTalking/data/avatars/my_avatar/expressions/<动作名>/`，默认不覆盖已有动作库。若要把原有静态帧库换成真实动作视频，在命令末尾添加 `--replace`；工具会先生成并校验新帧，再切换，失败时保留旧库。完成后重启 LiveTalking，让它重新载入帧库，再通过控制台或弹幕测试。没有相应动作库时，导播日志会提示回退状态与当前可用库。

动作素材应尽量是自然连续片段，而不是单张摆拍照；说话段落会按帧循环并由 Wav2Lip 同步嘴型。镜头和人脸位置差异过大、手遮挡嘴部或背景变化明显，都会造成融合跳动，需重新选取更匹配的片段。

导入器会把素材统一到 25 FPS，并保存 `motion.json`。连续视频默认正向循环，不再来回倒放；挥手等单次动作可用 `--playback once`，完成后保持最后一帧。只有素材首尾都回到同一个待机姿势时才加 `--shared-rest-pose`：播放器会先完成当前手势再切换，不会把手臂画面平移或把两个姿势叠在一起。旧帧库没有 `motion.json` 时保留原有播放方式。

`video_gen/build_video_avatar.py` 可把一组机位一致的本地连续视频建立为独立形象，保留旧形象供回退。这里的身体动作来自预先生成或录制的视频，Wav2Lip 在播放时同步口型；它仍然不是可任意控制关节的 3D 人物，也不能自动达到参考项目所用 Vidu 实时生成模型的动作范围。

## 10. 接入真实直播间弹幕

### 10.1 先验证通用接口

保持服务运行、打开舞台并在控制台点击「开播」，新开一个终端执行：

```bash
curl -X POST http://127.0.0.1:8795/api/danmaku \
  -H 'Content-Type: application/json' \
  -d '{"user":"测试观众","text":"你好，请做个简短的自我介绍","gift":0}'
```

礼物消息示例：

```bash
curl -X POST http://127.0.0.1:8795/api/danmaku \
  -H 'Content-Type: application/json' \
  -d '{"user":"测试观众","text":"送你一朵小花","gift":1}'
```

接口也兼容 `nick`、`content`、`kind` 和 `gift_value` 等转发字段。过滤规则位于 `director/moderation.json`，调度参数位于 `director/config.json` 的 `schedule` 中。礼物测试仅是本地队列模拟，不代表平台真实交易。

### 10.2 B 站

1. 在控制台的 **「B站直播间号」** 填写房间号。
2. 点击 **「连接B站弹幕」**。
3. 观察状态与事件日志，再用该直播间的真实弹幕验证。
4. 结束时点击「断开」。

也可在单独的终端运行转发工具：

```bash
director/.venv/bin/python director/tools/bilibili_relay.py --room 你的房间号
```

控制台直连与独立 relay 二选一，避免一条弹幕被转发两次。平台接口和风控会变化；如果直连失败，先查看日志中的房间解析、鉴权或网络错误。填房间号连接弹幕不会替你创建或开始平台直播。

### 10.3 抖音

仓库内提供转发适配器，**不包含完整的抖音弹幕采集服务**。先准备可用的 `douyinLive` WebSocket 服务，默认监听 `ws://127.0.0.1:1089`，再执行：

```bash
director/.venv/bin/python director/tools/douyin_relay.py --room 你的直播间号
```

如采集服务地址不同：

```bash
director/.venv/bin/python director/tools/douyin_relay.py \
  --room 你的直播间号 \
  --ws-base ws://127.0.0.1:1089 \
  --bridge http://127.0.0.1:8795
```

采集器需提供与适配器兼容的事件格式；仅运行本项目的 relay，不会自动启动第三方采集器。

## 11. 添加 OBS 直播画面

先从 [OBS 官方网站](https://obsproject.com/) 安装适合 Mac 的 OBS。确认第 6 步本地画面与声音正常，再进行推流设置。

### 11.1 手动添加浏览器源

1. 打开 OBS，创建一个场景。
2. 在「来源」点击 `+`，选择「浏览器」。
3. 粘贴以下一种 URL，并填写对应的宽高。
4. 勾选 **「通过 OBS 控制音频」**。
5. 在混音器中确认浏览器源有音量跳动，按需要设置音频监听。

| 来源 | URL | 宽 × 高 |
| --- | --- | --- |
| 竖屏完整舞台 | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all` | `1080 × 1920` |
| 纯数字人画面 | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=avatar` | `1080 × 1920` |
| 透明文字叠层 | `http://127.0.0.1:8795/stage?overlay=1` | `1080 × 1920` |
| 抖音横屏完整舞台 | `http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all&layout=douyin` | `1296 × 1080` |
| 抖音横屏文字叠层 | `http://127.0.0.1:8795/stage?overlay=1&layout=douyin` | `1296 × 1080` |

完整舞台已经包含数字人和文字，直接使用它最方便。需要自由排版时，再用「纯数字人画面 + 透明文字叠层」。透明叠层只有字幕、弹幕等内容，不建立数字人的音视频会话。

预览与 OBS 同时开着时可能听到两路声音；确认 OBS 收音正常后，将普通浏览器预览静音或关闭。正式推流前先在 OBS 录制一小段，回放检查画面、字幕和声音。使用纯数字人图层时，请在最终直播画面另行保留明确的 AI 生成标识。

### 11.2 可选：通过 OBS WebSocket 建场景

脚本会设置画布尺寸并重建它管理的同名场景，执行前先停止 OBS 推流和虚拟摄像头，并保留需要的场景备份。

1. OBS 打开 **「工具 → WebSocket 服务器设置」**。
2. 启用服务器，端口设为 `4455`。
3. 若启用认证，将密码写入本机 `~/.deepsea/obs/ws.password` 文件；文件只包含密码一行。
4. 保持本项目导播与 OBS 运行，在根目录执行：

   ```bash
   director/.venv/bin/python director/tools/obs_control.py setup
   ```

横屏布局并添加名字含 `FaceTime` 的真人摄像头：

```bash
director/.venv/bin/python director/tools/obs_control.py setup douyin --camera FaceTime
```

如使用其他摄像头，把 `FaceTime` 改为设备名称的一部分，并允许 OBS 访问摄像头。查看状态：

```bash
director/.venv/bin/python director/tools/obs_control.py status
```

### 11.3 推送到直播平台

在 OBS 中按直播平台提供的说明填写推流地址或登录账号，再手动点击 OBS 的「开始直播」。如果通过直播伴侣接入，可按平台支持情况使用 OBS 虚拟摄像头；虚拟摄像头主要传递视频，音频需要另行按平台要求路由。

本项目不会替你申请直播权限、配置平台账号或自动提交推流密钥。首次正式使用前，确认平台对 AI 数字人、合成声音和直播标识的要求。

### 11.4 Vidu 与 Parallels OBS/直播姬

此路径适用于 Mac 运行导播、LLM 与 TTS，Windows 虚拟机运行 OBS 和哔哩哔哩直播姬。Vidu 在云端生成数字人，OBS 浏览器源接收 Mac 的舞台页。

1. 在 `director/config.json` 将 `server.host` 改为 `"0.0.0.0"`，保留 `server.port` 为 `8795`，并按第 5.1 节配置 `renderer.provider: "vidu"`、`vidu.avatar_id` 和 API Key。重启 Mac 导播服务。
2. 确认 Windows 虚拟机可以访问 Mac 的 `http://<Mac可达地址>:8795/console`。如果打不开，检查 Parallels 网络模式、Mac 防火墙和监听地址；不要把这个无登录保护的控制台端口映射到公网。
3. 在 Windows OBS 添加浏览器源：`http://<Mac可达地址>:8795/stage?obs=1&role=obs&layer=avatar`，宽高设为 `1080 × 1920`。勾选「通过 OBS 控制音频」，关闭「不可见时关闭源」。先打开 OBS 场景并保持源可见。
4. 回到 Mac 本机控制台，点击「开播」并确认 Vidu 计费。舞台页会自动加入 RTC；只有收到数字人视频后导播才会继续启动回复调度。如果 25 秒内未接入，应用会尝试关闭该会话。
5. OBS 确认画面和音频后，启动 OBS 虚拟摄像机。在直播姬中选择 `OBS Virtual Camera` 作为摄像头。
6. 如直播姬没有 OBS 音频可选，可在 Windows 虚拟机安装 VB-CABLE 并重启。OBS「设置 → 音频 → 高级」中把监听设备选为 `CABLE Input`；在「高级音频属性」中把舞台浏览器源设为「监听并输出」。直播姬音频输入选择 `CABLE Output`，并检查 OBS 混音器和直播姬音量表。具体设备名称以 [VB-Audio 官方说明](https://vb-audio.com/Cable/) 为准。
7. 先在直播姬预览或短录制中确认画面、声音与口型同步，再手动开始平台直播。结束时先停止平台直播，再从 Mac 控制台点「下播」结束 Vidu 会话，最后关闭 OBS 虚拟摄像机或 OBS。

Parallels 虚拟机的 Mac 可达地址取决于网络模式；在 Windows 中用浏览器打开 Mac 的控制台地址，以实测可访问的地址填入 OBS。整条虚拟摄像机和音频路由要在本机实测，软件更新或虚拟机设置变化后也应复查。

## 12. 日常启动、停止与更新

### 日常启动

完成首次安装后，只需双击启动脚本或执行：

```bash
./启动-数字人直播-Mac.command
```

打开舞台、开启声音，先直接播报一句热机，再点击导播「开播」，最后在 OBS 或直播平台开始推流。保持 Mac 接电并避免自动睡眠。

### 正常停止

1. 在 OBS 或直播伴侣停止对外推流。
2. 点击控制台「下播」，停止自动调度并结束 Vidu 计费会话。
3. 在运行启动脚本的终端按 `Ctrl+C`，停止本次脚本启动的服务。
4. 单独启动的 Ollama、弹幕 relay 或其他外部采集器在各自终端停止。

启动器可能复用已经运行的服务；它只清理自己启动的进程。只点控制台「下播」不会退出模型和 Web 服务。

### 日志

```bash
tail -n 80 director/logs/livetalking.log
tail -n 80 director/logs/mlx_llm.log
tail -n 80 director/logs/director.log
```

使用云 LLM 或 Ollama 时，`mlx_llm.log` 可能不存在，或保留上次本地运行的记录。向他人反馈问题前，检查日志中是否含自己的台词、用户名、地址或其他个人信息。

### 更新代码

先停止服务，在项目根目录执行：

```bash
git pull --ff-only
bash scripts/setup-mac.sh
```

若 Git 提示存在本地修改，先检查并保存自己的改动，再继续更新。个人 `config.json`、模型、形象和克隆录音由本机保存；更新示例配置不会自动覆盖或迁移已有配置，新字段可对照 `director/config.example.json` 添加。

## 13. 常见问题

| 现象 | 检查方法与处理 |
| --- | --- |
| 找不到 `.venv/bin/python` | 在根目录重新执行 `bash scripts/setup-mac.sh`；不要使用另一项目的虚拟环境 |
| `uv`、`brew`、`ffmpeg` 找不到 | 重新打开终端，检查 Homebrew 的 `shellenv` 是否按安装提示写入 shell 配置 |
| 提示 Xcode 许可未接受 | 完成 Xcode 初始化或运行 `sudo xcodebuild -license`，然后重试开发工具 |
| `MPS available: False` | 检查 `uname -m` 是否为 arm64、macOS 与 PyTorch 是否支持 MPS，避免 Rosetta 环境；CPU 回退会明显变慢 |
| 找不到 `models/wav2lip.pth` | 完成第 4 步，检查是否把 `wav2lip256.pth` 重命名，避免文件重复扩展名 |
| 找不到 `coords.pkl` | 检查 `avatar_id`、解压目录层级和生成任务状态；每个 ID 需有完整帧目录与坐标文件 |
| 权重尺寸或模型张量不匹配 | 使用 256 版本权重；自己的形象显式带 `--img_size 256` 重新生成 |
| 第一次启动时间很长 | 看日志是否仍在下载模型；可以先用第 5.1 节的命令把模型下载完整，或切换 `say` 与云 LLM |
| 启动端口被占用 | 用 `lsof -nP -iTCP:8795 -sTCP:LISTEN` 检查具体进程；8010、11435 同理，回到对应终端正常停止 |
| 控制台正常但舞台没有画面 | 检查健康接口中的 `renderer_provider`、`renderer_ready` 和对应渲染器状态；刷新舞台重新连接 |
| Vidu 开播提示缺少配置 | 检查 `vidu.avatar_id` 和本机 `~/.config/vidu/api_key`；API Key 不要写入仓库配置 |
| Vidu 已创建但舞台超时 | 确认 Windows OBS 浏览器源已打开且可见、Windows 能访问 Mac `8795`、RTC/CDN 网络未被拦截 |
| Windows OBS 无法打开 Mac 舞台 | 检查 `server.host` 是否为 `0.0.0.0`、Mac 防火墙与 Parallels 网络；不要将无认证的控制台暴露到公网 |
| 直播姬有画面无声音 | 确认浏览器源启用 OBS 音频控制；按 11.4 检查 OBS 监听设备、VB-CABLE 和直播姬音频输入 |
| 日志只显示「空跑」 | 打开舞台并点击开启画面和声音，让它建立 WebRTC 会话 |
| 有画面但听不到声音 | 点击舞台的声音授权按钮，检查标签页静音、系统输出设备、TTS 状态；OBS 中检查浏览器源音频选项 |
| MLX 失败后声音变了 | 可能回退到了系统 `say`；查看控制台 TTS 错误，核对 MLX 依赖与模型是否完整 |
| `Tingting` 不存在 | 执行 `say -v '?'`，下载中文音色或选择本机已有音色 |
| 克隆音色没出现 | 检查 `director/voices/名字/mlx.json`、JSON 格式和相对录音路径；刷新或重启导播 |
| 自动回复提示 LLM 未配置/401 | 核对 Base URL、模型名、API Key；本地 LLM/Ollama 也需填非空占位 Key |
| 直接播报正常，但弹幕不回复 | 确认导播已点击「开播」、LLM 可用、消息未被过滤，查看队列和事件日志 |
| 挥手、换装没有效果 | 对应形象或表情素材未准备；这些功能依赖预生成帧库与 `wardrobe` 映射 |
| 画面或音频卡顿 | 关闭多余舞台会话与大负载程序；尝试云 LLM 或 `say`，分别定位口型、TTS、LLM 的负载 |
| OBS 连接被拒绝 | 检查 OBS WebSocket 4455、认证密码文件、是否仍在推流或开着虚拟摄像头 |
| B 站/抖音没有弹幕 | 核对房间号、直播状态、网络与采集服务日志；抖音 relay 需要外部 WebSocket 采集服务 |

基础诊断：

```bash
curl http://127.0.0.1:8795/api/health
curl http://127.0.0.1:8795/api/state
curl http://127.0.0.1:8010/api/admin/sessions
```

`health` 中的 `renderer_ready: true` 表示所选渲染器已就绪，不代表视频已到达舞台；同时查看 `renderer_provider`、控制台的「舞台页」状态与浏览器画面。

## 14. 项目结构与接口

```text
AI-avatar-live-streaming/
├── README.md                         # 从安装到开播的完整教程
├── 启动-数字人直播-Mac.command        # 日常启动入口
├── scripts/setup-mac.sh               # 环境与依赖安装
├── director/
│   ├── config.example.json           # 可公开的示例配置
│   ├── config.json                   # 本机配置，不上传
│   ├── requirements.txt              # 导播基础依赖
│   ├── requirements-mlx.txt          # 本地 MLX 依赖
│   ├── server.py                     # 8795 HTTP 服务
│   ├── persona.md                    # 主播人设
│   ├── moderation.json               # 弹幕过滤规则
│   ├── stage_panel.example.json      # 舞台说明卡示例
│   ├── live/                         # LLM、TTS、调度、弹幕与渲染桥接
│   ├── static/                       # 主播控制台与舞台页面
│   ├── tools/                        # OBS、B 站、抖音工具
│   ├── voices/                       # 个人克隆录音，不上传
│   └── logs/                         # 运行日志，不上传
└── LiveTalking/
    ├── app.py                        # 8010 数字人服务
    ├── requirements-mac.txt          # Mac / Wav2Lip 依赖
    ├── models/                       # 本机口型权重，不上传
    └── data/avatars/                 # 本机形象帧与坐标，不上传
```

常用导播接口：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/api/health` | LiveTalking、TTS、弹幕状态 |
| GET | `/api/state` | 队列、场控与当前状态 |
| POST | `/api/danmaku` | 接收弹幕或礼物事件 |
| POST | `/api/say` | 提交 `{"text":"要播报的话"}` 直接口播 |
| POST | `/api/live/start` | 开始自动调度 |
| POST | `/api/live/stop` | 停止自动调度 |
| POST | `/api/interrupt` | 打断当前语音 |

更多实现请查看 [director/server.py](director/server.py)；LiveTalking 原生接口参见 [LiveTalking/docs/api.md](LiveTalking/docs/api.md)。

## 15. 上游项目与许可

本项目的导播整合与新增代码按根目录 [GNU AGPL v3](LICENSE) 分发；第三方文件仍保留原版权和许可证。来源、改编范围与许可副本见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目是已有开源能力的整合与 Mac 工作流适配，感谢以下项目：

- [lipku/LiveTalking](https://github.com/lipku/LiveTalking)：实时口型、形象生成、WebRTC 与管理接口；源码保留其 Apache-2.0 许可与版权说明，见 [LiveTalking/LICENSE](LiveTalking/LICENSE)。
- [garycaogan/gary-ai-live-avatar](https://github.com/garycaogan/gary-ai-live-avatar)：导播、过滤、队列及 OBS 场控思路；相关改编文件保留来源说明，上游为 MIT。
- [cyber-xiaoya/cyber-xiaoya-live](https://github.com/cyber-xiaoya/cyber-xiaoya-live)：流式 LLM、分句、弹幕转发与 Mac 本地语音方案；上游为 AGPL-3.0，保留其许可和 NOTICE。
- [ml-explore/mlx](https://github.com/ml-explore/mlx)、[ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm)、[Blaizzy/mlx-audio](https://github.com/Blaizzy/mlx-audio)：Apple Silicon 上的本地模型运行能力。

不同模块和依赖保留各自许可。本仓库的代码许可不代表已获得模型权重、声音、人物肖像、视频素材或直播平台内容的商业使用权；请分别查看对应项目、模型卡和素材授权。
