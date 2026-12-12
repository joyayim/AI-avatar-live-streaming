#!/bin/bash
# Install isolated Python environments without touching existing user settings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MODE="${1:---mlx}"
case "$MODE" in
  --mlx|--basic) ;;
  -h|--help)
    echo "用法：bash scripts/setup-mac.sh [--mlx|--basic]"
    echo "默认 --mlx：安装本地 MLX LLM 和 OmniVoice；--basic：只安装基础导播依赖。"
    exit 0 ;;
  *) echo "未知选项：$MODE（可用 --mlx / --basic）"; exit 1 ;;
esac

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo "此安装脚本面向 Apple Silicon Mac，请在原生 arm64 终端运行。"
  exit 1
fi
UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$HOME/.local/bin/uv"
fi
if [ -z "$UV_BIN" ]; then
  echo "未找到 uv。请先根据 README 安装 uv（如 brew install uv），重新打开终端再运行。"
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "未找到 ffmpeg。请先安装（如 brew install ffmpeg）。"
  exit 1
fi

for component in LiveTalking director; do
  if [ ! -x "$ROOT/$component/.venv/bin/python" ]; then
    "$UV_BIN" venv --python 3.12 "$ROOT/$component/.venv"
  else
    echo "复用现有 $component/.venv，不删除虚拟环境。"
  fi
done

"$UV_BIN" pip install --python "$ROOT/LiveTalking/.venv/bin/python" -r LiveTalking/requirements-mac.txt
if [ "$MODE" = --mlx ]; then
  "$UV_BIN" pip install --python "$ROOT/director/.venv/bin/python" -r director/requirements-mlx.txt
else
  "$UV_BIN" pip install --python "$ROOT/director/.venv/bin/python" -r director/requirements.txt
fi

if [ ! -f director/config.json ]; then
  cp director/config.example.json director/config.json
  echo "已从模板创建 director/config.json。"
else
  echo "保留现有 director/config.json。"
fi
if [ ! -f director/stage_panel.json ]; then
  cp director/stage_panel.example.json director/stage_panel.json
fi
mkdir -p LiveTalking/models LiveTalking/data/avatars director/logs director/voices
chmod +x "$ROOT/启动-数字人直播-Mac.command"

echo "依赖安装完成；未下载模型权重或数字人素材。"
echo "下一步：按照 README 准备 wav2lip.pth 和 avatar，再运行一键启动脚本。"
if [ "$MODE" = --basic ]; then
  echo "基础模式：请将 config.json 的 tts.provider 改为 say 或 edge。"
  echo "请将 llm.base_url/model 留空（仅直接播报），或配置云 LLM / Ollama。"
fi
