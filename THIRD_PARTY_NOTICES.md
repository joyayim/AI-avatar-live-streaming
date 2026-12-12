# 第三方来源与修改说明

本项目将本地数字人渲染、直播导播、语音合成和 OBS 工具整合为 Mac 工作流。项目名称为 **AI Avatar Live Streaming**，与以下上游项目没有官方隶属关系。

| 来源 | 本仓库使用范围 | 保留的许可文件 |
| --- | --- | --- |
| [lipku/LiveTalking](https://github.com/lipku/LiveTalking) | `LiveTalking/` 的实时数字人引擎、WebRTC、形象生成及管理页面 | [Apache-2.0](LiveTalking/LICENSE) |
| [garycaogan/gary-ai-live-avatar](https://github.com/garycaogan/gary-ai-live-avatar) | 导播控制台、队列、路由、弹幕过滤和 OBS 工具的基础实现 | [MIT，含原版权声明](third_party/licenses/gary-ai-live-avatar/LICENSE) |
| [cyber-xiaoya/cyber-xiaoya-live](https://github.com/cyber-xiaoya/cyber-xiaoya-live) | `director/live/llm.py` 的流式 LLM 与分句逻辑，`director/tools/douyin_relay.py` 的转发逻辑，Mac 本地 TTS 集成参考 | [AGPL-3.0](third_party/licenses/cyber-xiaoya-live/LICENSE)、[原始 NOTICE](third_party/licenses/cyber-xiaoya-live/NOTICE) |

本仓库的导播整合与新增代码按根目录 [GNU AGPL v3](LICENSE) 分发；第三方文件仍保留原版权、署名与许可证。依赖库、模型权重和声像素材各自遵循其发布方的许可，不因本仓库的许可证而获得额外授权。

## 本项目的修改（2026-12-12）

- `LiveTalking/` 基于上游提交 `2aa3ca11ab48d519997bed3b9a274faaa68c4604`，以源码快照纳入本仓库。
- 修改了 `LiveTalking/avatars/base_avatar.py`、`avatars/wav2lip_avatar.py`、`avatars/wav2lip/genavatar.py`、`avatars/musetalk/genavatar.py` 和 `server/routes.py`，用于 Mac 运行、形象生成与导播交互；调整默认配置以配合本地直播。
- `director/` 将导播逻辑与 LiveTalking、MLX OmniVoice、本地 OpenAI 兼容 LLM 服务、B 站弹幕、OBS 分层舞台集成，并加入相关测试。
- 增加 Mac 依赖清单、安装脚本、配置驱动的启动脚本及中文教程。

## 素材范围

仓库不包含数字人视频、生成的个人形象、克隆声音参考、模型权重或 API 密钥。`refs/` 下的参考仓库不参与发布；这里只保留必要的许可和署名副本。Cyber Xiaoya 上游 NOTICE 中列出的人物、声音、人设文案和品牌素材不随本项目再分发。
