# Mac 本地 AI 数字人直播指南

> 完整的安装、配置、模型准备、弹幕与 OBS 操作教程已整理到根目录 **[README.md](README.md)**。新安装请从该教程的第 1 步开始；下文保留原本的本机使用笔记。

本方案专为 **Apple Silicon Mac（M1/M2/M3/M4/M5）** 打造，融合了以下三个开源项目的核心能力：
- **Vidu S3 Avatar Component**：可选的云端实时数字人渲染；切换到 Vidu 时需先配置形象 ID 和密钥。
- **[lipku/LiveTalking](https://github.com/lipku/LiveTalking)**（`:8010`）：本地 PyTorch MPS 实时口型驱动 + WebRTC 推流，可作为备用渲染器（零云端渲染费）。
- **[cyber-xiaoya/cyber-xiaoya-live](https://github.com/cyber-xiaoya/cyber-xiaoya-live)**（Mac 版）：本机 **MLX OmniVoice** 离线语音合成与零样本声音克隆、`edge-tts` / macOS `say` 热切换、流式分句与抖音弹幕转发。
- **[garycaogan/gary-ai-live-avatar](https://github.com/garycaogan/gary-ai-live-avatar)**（`:8795`）：弹幕安全过滤（`moderation.json`）、规则识别与礼物优先排队（`queue.py`/`router.py`）、OBS 分层舞台页 `/stage` 与主播控制台 `/console`。

---

## 一、一键启动与首测（不需要 LLM Key 也能开口说话）

1. 双击根目录的 **`启动-数字人直播-Mac.command`**（或在终端执行 `chmod +x 启动-数字人直播-Mac.command && ./启动-数字人直播-Mac.command`）。
2. 启动完成后会自动在浏览器打开主播控制台 `http://127.0.0.1:8795/console`。
3. 点击右上角 **「竖屏舞台 /stage」** 打开舞台页，点击页面中央 **「点击开启画面和声音」** 即可看到本地数字人画面。
4. 回到控制台的 **「即时口播 & 语音热机」**，输入任意文字，点击 **「直接播报（TTS + 嘴型）」**，即可实测 MLX OmniVoice 本地语音合成与数字人口型同步。

> 若当前机器未签署 Xcode 许可，请勿调用系统的 `/usr/bin/python3` 或 `/usr/bin/git`，所有脚本均已绑定 `LiveTalking/.venv/bin/python` 与 `director/.venv/bin/python`。

---

## 二、配置大模型（LLM）实现全自动聊天直播

1. 在控制台 **「大模型（LLM）与人设」** 卡片中：
   - 点 **「填入 DeepSeek」**（`https://api.deepseek.com/v1` / `deepseek-chat`）或 **「填入本机 Ollama」**（`http://127.0.0.1:11434/v1` / `qwen2.5:7b`）；
   - 填入你的 `API Key`（本机 Ollama 可填 `ollama`），点击 **「保存配置」**。
2. 也可以直接编辑 `director/config.json` 的 `llm` 字段，或通过 `director/persona.md` 修改主播性格与直播规矩。
3. 点击控制台 **「开播」**，即可开始自动接弹幕、礼物插队答谢以及无人发言时的自动暖场。

---

## 三、克隆自己的声音（MLX OmniVoice 离线合成）

1. 在 `director/voices/` 下新建子目录（如 `director/voices/myvoice/`），放入 **10~20 秒** 干净、无背景音乐的人声录音 `ref.wav`。
2. 同目录创建 `mlx.json`：
   ```json
   {
     "label": "我的克隆音色",
     "ref_audio": "ref.wav",
     "ref_text": "这里写录音里一字不差的原话"
   }
   ```
3. 在控制台 **「语音引擎」** 选择 `mlx` 并选中你的克隆音色即可即时生效。
4. **注意**：扩散步数 `tts.mlx_num_steps` 建议保持 `32`；切勿开启 `mlx_instruct`，否则克隆音色会跑偏。

---

## 四、定制自己的数字人形象 & 衣柜换装

1. 启动后访问 `http://127.0.0.1:8010/avatars.html`（或控制台右上角 **「形象管理」**），上传静默/微动的人像视频，生成新的 `avatar_id`（模型选 `wav2lip`）。
2. 如需单形象直接开播，修改 `director/config.json` 中的 `livetalking.avatar_id`。
3. 如需实现弹幕「换件衣服」切换多套造型，提前生成多套服装对应的 `avatar_id` 并写入 `director/config.json` 的 `wardrobe`：
   ```json
   "wardrobe": {
     "卫衣": "wav2lip_hoodie",
     "西装": "wav2lip_suit"
   }
   ```

---

## 五、Vidu 实时数字人（可选渲染器）

Vidu 组件版接收本项目生成的中文语音和回复文本，再返回 RTC 数字人画面；聊天模型和 TTS 仍在 Mac 运行。请先在 Vidu 控制台创建/导入形象，并把 Vidu 提供的 `avatar_id` 写入 `director/config.json` 的 `vidu.avatar_id`。项目只会把配置的 Vidu 形象标识/资源地址和回复文本、合成语音用于渲染，不会自动上传聊天或弹幕附件中的图片。

API Key 不要放进 `config.json` 或同步到 iCloud。默认从本机文件 `~/.config/vidu/api_key` 读取，也支持环境变量 `VIDU_API_KEY`。创建密钥文件时使用你自己的终端编辑器，并限制读取权限：

```bash
mkdir -p ~/.config/vidu
chmod 700 ~/.config/vidu
nano ~/.config/vidu/api_key
chmod 600 ~/.config/vidu/api_key
```

将 `renderer.provider` 设为 `vidu`。Vidu 会话按服务当前规则计费；费用可能变化，开播前请以 Vidu 控制台显示的资费与条款为准。控制台会先弹出确认，应用不会随 Mac 启动自动建立 Vidu 会话。点击「开播」后，OBS 舞台需在 25 秒内加入 RTC 并收到数字人画面，否则应用会尝试结束会话。

你在 Parallels 的 Windows 虚拟机里同时使用 OBS 和哔哩哔哩直播姬，接线如下：

先把 `director/config.json` 的 `server.host` 设为 `0.0.0.0`，重启导播服务，再从 Windows 测试 Mac 的 `8795` 页面。该控制台没有登录保护，只让可信的 Parallels 私有网络访问，不要将端口映射到公网。

1. Mac 一键启动项目后，在 Windows OBS 添加浏览器源，指向 `http://<Mac 在 Parallels 网络中的地址>:8795/stage?obs=1&role=obs&layer=avatar`，尺寸设为 `1080×1920`。勾选浏览器源的「通过 OBS 控制音频」，并关闭「不可见时关闭源」，让 RTC 连接保持在线。
2. OBS 选择「启动虚拟摄像机」；在哔哩哔哩直播姬里把 OBS Virtual Camera 选作视频设备。OBS 虚拟摄像机只传视频，数字人声音要单独路由。
3. 如直播姬没有可直接选择的 OBS 音频设备，可在 Windows 虚拟机里安装 VB-CABLE 并重启。OBS 的「设置 → 音频 → 高级」将监听设备选为 `CABLE Input`；在「高级音频属性」里把舞台浏览器源设为「监听并输出」。直播姬的麦克风/音频输入选择 `CABLE Output`，并确认 OBS 混音器电平和直播姬音量表都有反应，避免同时采集另一支麦克风造成回声。
4. 先打开 OBS 场景并让浏览器源保持可见，再回 Mac 本机控制台点击「开播」并确认费用。应用创建 Vidu 会话后，OBS 舞台会自动加入 RTC；结束时先停止直播姬的对外直播，再点「下播」结束 Vidu 会话。

Parallels 的 Windows 与 Mac 网络互通、浏览器能访问 Mac 的 `8795` 端口，以及直播姬实际识别 OBS 虚拟摄像机和音频路由，仍需在这台虚拟机里做一次画面/声音测试。此文档不调用付费接口。
VB-CABLE 安装包与设备命名以 [VB-Audio 官方页面](https://vb-audio.com/Cable/) 为准；Mac 导播服务在 `0.0.0.0:8795` 监听时，首次访问也可能需要在 macOS 防火墙中允许该服务。

## 六、接 OBS 推流与抖音直播伴侣

### 方式 1：手动在 OBS 添加浏览器源
- **竖屏完整画面（1080×1920）**：`http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all`
- **纯数字人图层**：`http://127.0.0.1:8795/stage?obs=1&role=obs&layer=avatar`
- **纯透明文字叠层**：`http://127.0.0.1:8795/stage?overlay=1`
- **抖音横屏模式（1296×1080）**：`http://127.0.0.1:8795/stage?obs=1&role=obs&layer=all&layout=douyin`

> 添加浏览器源时请务必勾选 **「通过 OBS 控制音频」**，并保留页面左上角的「AI 实时生成画面」合规标识。

### 方式 2：使用 OBS WebSocket 一键建场景
在 OBS 打开「工具 → WebSocket 服务器设置」（端口 `4455`），若启用了密码则写入 `~/.deepsea/obs/ws.password`，然后运行：
```bash
# 竖屏直播场景
director/.venv/bin/python director/tools/obs_control.py setup

# 抖音横屏直播间（1296x1080，左下角带真人摄像头）
director/.venv/bin/python director/tools/obs_control.py setup douyin --camera FaceTime
```

---

## 七、接入真实直播间弹幕

- **任意平台通用接口**：向 `http://127.0.0.1:8795/api/danmaku` 发送 POST JSON（同时兼容 `{"user","text","gift"}` 和 `cyber-xiaoya-danmaku` 的 `{"nick","content","kind","gift_value"}`）。
- **抖音弹幕转发**：配合 `douyinLive`（`ws://127.0.0.1:1089`）运行：
  ```bash
  director/.venv/bin/python director/tools/douyin_relay.py --room 你的直播间号
  ```

---

## 八、直播前检查清单

1. Mac 插好电源，系统设置关闭「显示器关闭时防止自动睡眠」。
2. 点击控制台 **「一键热机打招呼」**，让 MLX OmniVoice 完成首次图编译（约 2~3 秒），正式开播零首句卡顿。
3. 使用 `curl -s http://127.0.0.1:8795/api/health` 可随时检查 LiveTalking 与 TTS 状态。
