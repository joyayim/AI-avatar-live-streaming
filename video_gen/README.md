# 本地连续视频动作

原照片动作库通过位移、形变和姿势淡入模拟动作，无法提供真实的手腕和手指运动。本目录把本机视频模型生成的连续片段导入 LiveTalking；每帧身体和头部保留视频运动，播放时由 Wav2Lip 同步口型。

当前本机环境包含 `Wan-Fun-5B-mlx/`、`mlx-video-src/`、`.venv/` 和模型权重。它们需要另外准备，仓库不包含权重、人物素材或生成的视频。模型本身的依赖与许可见其来源说明；不要把个人形象、模型与缓存提交到代码仓库。

已生成的素材保存在 `clips/`。查看整段视频，尤其是中间帧的手指、脸部和收手过程，再导入。生成模型可能出现手部瑕疵；动作文字也不保证模型一定执行正确。

在已有本机环境中补充表情片段：

```bash
video_gen/.venv/bin/python video_gen/generate_motion_clips.py happy curious shy heart wink
```

此命令仅使用已下载的本地模型，逐段生成，保留已有视频。需要重做某一段时，先把旧片段移到其他文件名留作对比。

从首尾回到同一待机姿势的连续视频建立独立形象：

```bash
LiveTalking/.venv/bin/python video_gen/build_video_avatar.py \
  --avatar-id real_room_video_v1 \
  --clip neutral=video_gen/clips/neutral.mp4 \
  --clip talk=video_gen/clips/talk.mp4 \
  --clip wave=video_gen/clips/wave.mp4 \
  --clip happy=video_gen/clips/happy.mp4 \
  --clip curious=video_gen/clips/curious.mp4 \
  --clip shy=video_gen/clips/shy.mp4 \
  --clip heart=video_gen/clips/heart.mp4 \
  --clip wink=video_gen/clips/wink.mp4
```

导入在临时目录完成，人脸检测失败时不会留下半成品；已有同名形象不会被覆盖。准备好后将本机 `director/config.json` 的 `livetalking.avatar_id` 改成新 ID，再重启 LiveTalking 和导播服务。

播放器读取每个动作库的 `motion.json`：说话片段正向循环，互动动作播放一次，收手后接回说话或待机片段，避免回复较长时停在末帧。手势尚未结束时，下一动作等它完成再接入；姿态切换不会再移动下半幅画面。待机动作间隔也留出自然停顿。

这是连续视频素材加实时口型的本地方案，动作范围受现有片段限制。参考项目 `gary-ai-live-avatar` 与 `cyber-xiaoya-live` 的身体动作来自 Vidu 实时视频生成，它们的动作范围取决于该服务，不能只靠 Wav2Lip 或调整图片位移复制。
