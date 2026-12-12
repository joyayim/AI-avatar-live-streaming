# 本地克隆音色目录（MLX OmniVoice）

参考 `cyber-xiaoya-live` Mac 版方案：无需云端 TTS 费用，在本机 Apple Silicon 上零样本克隆音色。

## 添加方法

1. 在 `director/voices/` 下新建一个子目录，例如 `director/voices/myvoice/`。
2. 放入一段 **10~20 秒** 干净、无背景音乐的 WAV 人声录音（如 `ref.wav`）。
3. 同目录下新建 `mlx.json`：

```json
{
  "label": "我的克隆音色",
  "ref_audio": "ref.wav",
  "ref_text": "这里填写 ref.wav 里逐字说出的完整中文文本"
}
```

4. 打开控制台 `http://127.0.0.1:8795/console`，在语音引擎中选择 `mlx` 并切换音色即可实时生效（无需重启）。

## 注意事项

- 扩散步数 `tts.mlx_num_steps` 保持默认 `32` 最稳，低于 `16` 会出现声音破碎伪影。
- 不要配置 `mlx_instruct` 风格指令，实测会把克隆音色带偏（甚至变成男声）。
