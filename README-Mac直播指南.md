# Mac 数字人直播进阶指南

从 [README 快速开始](README.md#快速开始) 完成安装和首测后，按需打开下面的操作。除非另有说明，命令在项目根目录执行，默认导播端口为 `8795`，LiveTalking 端口为 `8010`。

[本地 MLX](#本地-mlx-与配置管理) · [语音与克隆音色](#语音与克隆音色) · [自定义形象与动作](#自定义形象与动作) · [平台弹幕](#平台弹幕与通用接口) · [OBS WebSocket](#用-obs-websocket-建场景) · [Vidu](#vidu-云端渲染) · [诊断与接口](#诊断与接口)

## 本地 MLX 与配置管理

1. 停止正在运行的服务，在根目录执行 `bash scripts/setup-mac.sh --mlx`。脚本保留已有配置。
2. 在 `director/config.json` 中按需启用本地模型：

   | 功能 | 对应配置 |
   | --- | --- |
   | MLX 大模型 | `llm.base_url` 设为 `http://127.0.0.1:11435/v1`；`llm.model` 设为 `mlx-community/Qwen2.5-3B-Instruct-4bit`；`llm.api_key` 设为占位值 `local-mlx`。 |
   | OmniVoice 语音 | `tts.provider` 设为 `mlx`；默认 `tts.mlx_model` 为 `mlx-community/OmniVoice-bfloat16`。 |

3. 运行 `./启动-数字人直播-Mac.command`。确认口播和助理对话都能输出声音。修改本地 `llm.model` 后需重启模型进程以加载新模型。

首次运行会按需从 Hugging Face 下载。也可在完成 MLX 安装后按需预下载，只保留自己会用到的那一行：

```bash
director/.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/Qwen2.5-3B-Instruct-4bit")
snapshot_download("mlx-community/OmniVoice-bfloat16")
PY
```

本地模型通常缓存于 `~/.cache/huggingface/hub`。启动脚本保留已有 `HF_ENDPOINT`，未指定时用 `https://huggingface.co`。若下载失败，先检查网络、磁盘空间、模型权限和日志；不必删除已下载的缓存。

使用云端 LLM 时，可在控制台填密钥，保存到本机的 `director/config.json`；该文件已被 Git 忽略。也可将 `llm.api_key` 留空，使用 `llm.key_file` 指定独立密钥文件，或在同一终端设置 `LLM_API_KEY` 后启动。读取优先级为配置里的 `api_key` → `key_file` → 环境变量；控制台留空密钥字段只会保留已有值，需要清空时请编辑 JSON 文件。

<details>
<summary>安装失败时：逐条运行 Python 环境安装命令</summary>

确认 `uv`、`ffmpeg` 已按主教程安装，再运行：

```bash
uv python install 3.12
uv venv --python 3.12 LiveTalking/.venv
uv venv --python 3.12 director/.venv
uv pip install --python LiveTalking/.venv/bin/python -r LiveTalking/requirements-mac.txt
uv pip install --python director/.venv/bin/python -r director/requirements-mlx.txt
```

只装基础版时，最后一行改用 `director/requirements.txt`。不要在已有环境上重复创建虚拟环境。`director/config.json` 不存在时才从 `director/config.example.json` 复制。日常不需要激活虚拟环境，启动器会使用对应环境里的 Python。

</details>

## 语音与克隆音色

在 **「即时口播 & 语音热机 → 语音引擎」** 切换后，直接播报一句试听：

| 引擎 | 适用场景 | 准备项 |
| --- | --- | --- |
| `say` | 快速首测和备用 | macOS 系统音色。默认 `Tingting`，可用 `say -v '?'` 查看已安装音色，按需修改 `tts.say_voice`。 |
| `edge` | 在线中文语音 | 网络和 `edge-tts`。默认 `zh-CN-XiaoxiaoNeural`，对应 `tts.edge_voice`。 |
| `mlx` | 本地语音与声音克隆 | `--mlx` 依赖与 OmniVoice 模型；首次加载可能较慢。 |

若 `mlx` 或 `edge` 合成失败，导播会尝试用系统 `say` 播报。听到音色突然变了时，先查看控制台的运行日志。

### 导入自己的音色

1. 录一段约 10～20 秒的清晰单人语音，使用自己的声音或已获得授权的声音，避免背景音乐。
2. 创建目录并将录音转换为单声道 WAV：

   ```bash
   mkdir -p director/voices/myvoice
   ffmpeg -i "$HOME/Downloads/my-recording.m4a" -ac 1 -ar 24000 director/voices/myvoice/ref.wav
   ```

3. 在同一目录创建 `mlx.json`，把 `ref_text` 替换为录音实际说出的内容：

   ```json
   {
     "label": "我的声音",
     "ref_audio": "ref.wav",
     "ref_text": "这里填写录音中的原话。"
   }
   ```

4. 在控制台将「语音引擎」选为 `mlx`，在「克隆音色」里选「我的声音」，用短句试听。若列表未出现新音色，检查路径和 JSON 格式，刷新或重启导播。

`ref_audio` 相对 `mlx.json` 所在目录解析；`tts.mlx_num_steps` 可先保留默认 `32`。音色目录已被 Git 忽略，请自行保存参考录音。

## 自定义形象与动作

### 从视频创建形象

从正面、光线稳定且脸部清晰的视频开始，先截一小段进行验证。首次启动前可用命令行直接生成形象：

```bash
mkdir -p LiveTalking/data/input
ffmpeg -i "$HOME/Movies/my-avatar.mp4" -t 10 -an -vf "fps=25,scale=720:-2" LiveTalking/data/input/my-avatar-25fps.mp4
(
  cd LiveTalking
  PYTHONPATH=. .venv/bin/python avatars/wav2lip/genavatar.py \
    --video_path data/input/my-avatar-25fps.mp4 \
    --avatar_id my_avatar --img_size 256 --face_det_batch_size 4
)
```

本项目使用 256 权重，命令行的 `--img_size 256` 不要省略。首次人脸检测可能下载 S3FD 权重；若自动下载失败，从 [S3FD 权重地址](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth) 下载，保存为 `LiveTalking/avatars/wav2lip/face_detection/detection/sfd/s3fd.pth`，再重试生成。Mac 上素材预处理可能走 CPU，速度与实时口型推理不同。

若已经运行 LiveTalking，也可以在浏览器打开 `http://127.0.0.1:8010/avatars.html`，新增形象，选择 `wav2lip`，填入新 ID 并上传视频，保留「Face大小」`256`，等待生成任务成功。

**启用新形象：** 确认 `LiveTalking/data/avatars/my_avatar/` 下有 `full_imgs/`、`face_imgs/` 和 `coords.pkl`，再将 `director/config.json` 的 `livetalking.avatar_id` 改为 `"my_avatar"`。停止旧进程，重新启动并刷新舞台。

### 设置衣柜和动作

1. 为每一套服装准备一份完整形象，例如 `my_hoodie` 和 `my_suit`。
2. 在 `director/config.json` 中编辑 `wardrobe`，把服装名称映射到对应 ID。以下是字段片段：

   ```jsonc
   "wardrobe": {
     "卫衣": "my_hoodie",
     "西装": "my_suit"
   }
   ```

3. 重启后在控制台的衣柜区域切换，或发送包含服装名的测试弹幕。衣柜切换的是预先生成的形象。

Wav2Lip 根据语音修改嘴部；挥手、比心和肩部动作来自预先录制或生成的视频。在同一机位、光线和衣服下录短片，让手留在画面内并避免遮脸。以 `wave` 为例：

```bash
LiveTalking/.venv/bin/python LiveTalking/avatars/wav2lip/genmotion.py \
  --video "$HOME/Movies/my-avatar-wave.mp4" \
  --avatar-id my_avatar --action wave --img-size 256 --face-det-batch-size 4 \
  --playback once
```

工具会生成 `LiveTalking/data/avatars/my_avatar/expressions/wave/`，并写入 `motion.json`。如果视频首尾确实回到同一待机姿势，可以加 `--shared-rest-pose`。只有要更新现有动作库时才加 `--replace`；工具先生成并检查新帧，失败时保留原库。生成后重启 LiveTalking，在控制台触发对应动作。

动作名与配置里的 `actions[].expression` 对应。需要一次从 `neutral`、`talk`、`wave` 等连续片段建立完整形象，可用 [本地连续视频动作指南](video_gen/README.md) 的 `build_video_avatar.py`。动作范围取决于已有素材。

## 平台弹幕与通用接口

调通顺序建议为：**模拟弹幕 → 通用 HTTP 接口 → 真实平台**。打开舞台、验证 LLM 可用并在控制台开启导播调度，然后在另一个终端发送一条测试弹幕：

```bash
curl -X POST http://127.0.0.1:8795/api/danmaku \
  -H 'Content-Type: application/json' \
  -d '{"user":"测试观众","text":"你好，请简短介绍自己","gift":0}'
```

将 `gift` 改为正数可模拟礼物。接口也接受 `nick`、`content`、`kind` 和 `gift_value` 等转发字段。过滤规则见 [`director/moderation.json`](director/moderation.json)；回复间隔、过期时间与调度策略由 `director/config.json` 的 `schedule` 控制。

| 平台 | 接入步骤 |
| --- | --- |
| B 站 | 首选[控制台接入](README.md#接入真实弹幕)。如果要独立运行，在新终端执行 `director/.venv/bin/python director/tools/bilibili_relay.py --room 123456`，将 `123456` 换成实际房间号。控制台连接和转发工具二选一，避免重复入队。 |
| 抖音 | 先启动兼容 `douyinLive` 的 WebSocket 采集服务，再运行下方命令。房间号用实际值替换；采集端端口不同时替换 `--ws-base`。 |

```bash
director/.venv/bin/python director/tools/douyin_relay.py \
  --room 123456 --ws-base ws://127.0.0.1:1089 --bridge http://127.0.0.1:8795
```

观察导播的「运行日志」和「排队中」。通用接口能入队而真实弹幕不能时，检查采集与转发日志、房间号、采集服务端口和平台连接状态。

## 用 OBS WebSocket 建场景

适合同一台 Mac 上的 OBS。脚本会设置画布并重建自己管理的同名场景；请保存已有场景集合，并先停止推流与虚拟摄像机。

1. 在 OBS 打开 **「工具 → WebSocket 服务器设置」**，启用服务器并使用端口 `4455`。
2. 若开启 OBS 认证，将密码单独放在 `~/.deepsea/obs/ws.password`，文件仅一行。
3. 保持 OBS 与导播运行，执行对应的场景命令：

   ```bash
   # 竖屏场景
   director/.venv/bin/python director/tools/obs_control.py setup

   # 抖音横屏场景，附加名称包含 FaceTime 的摄像头
   director/.venv/bin/python director/tools/obs_control.py setup douyin --camera FaceTime
   ```

4. 确认场景、浏览器源与混音器状态，录一段回放。需要检查 WebSocket 连接与输入状态时，运行 `director/.venv/bin/python director/tools/obs_control.py status`。其它摄像头请用实际设备名的一部分替换 `FaceTime`。

## Vidu 云端渲染

Vidu 接收回复文本及语音，在云端返回 RTC 数字人画面。导播和 TTS 仍在 Mac；LLM 可选本地或兼容的云端服务。使用 Vidu 时可跳过本地 Wav2Lip 权重和形象准备。

1. 在 Vidu 侧创建或准备可用形象，把其 ID 写入 `director/config.json` 的 `vidu.avatar_id`，将 `renderer.provider` 改为 `"vidu"`。如果只想先测试语音，可保留 `tts.provider` 为 `"say"` 并暂时禁用 LLM。
2. 提供 `VIDU_API_KEY` 环境变量，或在默认的本机文件中保存密钥：

   ```bash
   mkdir -p ~/.config/vidu
   chmod 700 ~/.config/vidu
   nano ~/.config/vidu/api_key
   chmod 600 ~/.config/vidu/api_key
   ```

   避免把密钥放入仓库或同步目录。如果环境变量和文件都存在，代码优先读取环境变量。
3. 重启导播。在 OBS 添加 [完整竖屏舞台浏览器源](README.md#接入-obs)，保持源可见，关闭「不可见时关闭源」，确保 OBS 可访问该舞台。
4. 从 **Mac 本机** 的控制台点击 **「开播」** 并确认计费。OBS 舞台会尝试加入 RTC。看到数字人画面后，口播一句验证声音；如果 OBS 舞台在 25 秒内未能接入，应用会尝试结束会话。
5. 测试结束先停止外部推流（若已开始），再点控制台 **「下播」**。若日志提示结束失败，去 Vidu 控制台检查会话状态。资费以服务商当时显示的规则为准。

### Parallels 与直播姬

适合 Mac 运行导播，Windows 虚拟机运行 OBS 与哔哩哔哩直播姬。若 OBS 已能直接推流，可用主教程的 OBS 流程，无需虚拟摄像机。

1. 将 `director/config.json` 的 `server.host` 改为 `"0.0.0.0"`，保留默认端口 `8795`，重启导播。从 Windows 浏览器访问 `http://<Mac 在虚拟机网络中可达的地址>:8795/console`，确认两端可连接。控制台没有账号登录，仅向可信的虚拟机网络开放，不做公网端口映射。
2. 在 Windows OBS 添加舞台浏览器源，把 URL 中的 `127.0.0.1` 换成上一步可达的 Mac 地址。宽高设为 `1080 × 1920`，启用「通过 OBS 控制音频」，关闭「不可见时关闭源」。
3. OBS 选择 **「启动虚拟摄像机」**，在直播姬选择 `OBS Virtual Camera` 作为视频输入。虚拟摄像机不传输声音。
4. 如需给直播姬独立路由声音，可在 Windows 安装 [VB-CABLE](https://vb-audio.com/Cable/) 并按安装说明重启。OBS 的声音监听设备选 `CABLE Input`，浏览器源的「高级音频属性」选「监听并输出」，直播姬音频输入选 `CABLE Output`。
5. 使用 Vidu 时，先让 OBS 的舞台源保持可见，再回 Mac 本机控制台开播并确认计费。确认 OBS 混音器和直播姬都有电平，检查画面和口型同步后再开始平台直播。结束时先停止平台推流，然后点控制台「下播」。

## 诊断与接口

| 要查什么 | 命令或检查位置 |
| --- | --- |
| 导播、TTS、渲染器、B 站状态 | `curl http://127.0.0.1:8795/api/health` |
| 场控、队列、舞台连接 | `curl http://127.0.0.1:8795/api/state` |
| LiveTalking 会话（仅本地渲染） | `curl http://127.0.0.1:8010/api/admin/sessions` |
| 本地 MLX 模型 | `curl http://127.0.0.1:11435/v1/models` |
| 端口占用 | `lsof -nP -iTCP:8795 -sTCP:LISTEN`；其他端口替换 `8795`。 |
| PyTorch 能否调用 MPS | `LiveTalking/.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"`；Apple Silicon 原生环境预期为 `True`。 |
| Vidu 创建成功但舞台连接超时 | 检查 OBS 源是否保持可见、能否加载 Mac 舞台，以及 RTC 网络。确认旧 Vidu 会话已经结束再重试。 |
| 连上虚拟机但直播姬无声 | 顺序检查浏览器源的 OBS 音频、OBS 监听设备、VB-CABLE、直播姬输入和各环节电平。 |

日志位于 `director/logs/`。三个进程分别记录在 `livetalking.log`、`mlx_llm.log` 与 `director.log`；停用相应模块时日志可能不存在，或只保留旧记录。反馈问题时请注明渲染器、TTS 选项和复现步骤，分享前检查日志里的私密信息。

常用写入接口：`POST /api/say` 接收 `{"text":"要播报的文字"}`；`POST /api/danmaku` 接收弹幕或礼物；`POST /api/live/start` 与 `POST /api/live/stop` 控制调度；`POST /api/interrupt` 打断当前语音。完整路由见 [`director/server.py`](director/server.py)，口型服务原生接口见 [LiveTalking API](LiveTalking/docs/api.md)。
