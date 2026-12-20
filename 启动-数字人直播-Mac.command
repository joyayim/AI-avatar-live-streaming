#!/bin/bash
# Mac 本地 AI 数字人直播：配置驱动的一键启动。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

LT_PY="$ROOT/LiveTalking/.venv/bin/python"
DIR_PY="$ROOT/director/.venv/bin/python"
LT_LOG="$ROOT/director/logs/livetalking.log"
LLM_LOG="$ROOT/director/logs/mlx_llm.log"
DIR_LOG="$ROOT/director/logs/director.log"
if [ ! -x "$DIR_PY" ]; then
  echo "缺少虚拟环境：$DIR_PY"
  echo "请先按照 README 运行：bash scripts/setup-mac.sh"
  exit 1
fi
mkdir -p "$ROOT/director/logs"

# Read JSON without eval or emitting API keys. Existing config is never overwritten.
CFG_VALUES="$("$DIR_PY" - "$ROOT" <<'PY'
import json
import pathlib
import shutil
import sys
from urllib.parse import urlparse

root = pathlib.Path(sys.argv[1])
path = root / 'director/config.json'
if not path.exists():
    shutil.copyfile(root / 'director/config.example.json', path)
try:
    cfg = json.loads(path.read_text(encoding='utf-8'))
    lt = cfg.get('livetalking') or {}
    avatar = str(lt.get('avatar_id') or 'wav2lip256_avatar1')
    if avatar in ('.', '..') or any(c in avatar for c in '/\\\r\n'):
        raise ValueError('livetalking.avatar_id 必须是 avatars 下的单层目录名')
    lt_url = str(lt.get('url') or 'http://127.0.0.1:8010').rstrip('/')
    lt_parsed = urlparse(lt_url)
    if lt_parsed.scheme != 'http' or not lt_parsed.hostname:
        raise ValueError('一键脚本需要 http 类型的 livetalking.url')
    lt_port = lt_parsed.port or 80
    lt_local = lt_parsed.hostname in ('localhost', '127.0.0.1', '::1')
    llm = cfg.get('llm') or {}
    llm_base = str(llm.get('base_url') or '').rstrip('/')
    llm_parsed = urlparse(llm_base)
    local_mlx = (llm_parsed.scheme == 'http' and
                 llm_parsed.hostname in ('localhost', '127.0.0.1', '::1') and
                 llm_parsed.port == 11435)
    llm_model = str(llm.get('model') or 'mlx-community/Qwen2.5-3B-Instruct-4bit')
    server = cfg.get('server') or {}
    renderer = cfg.get('renderer') or {}
    renderer_provider = str(renderer.get('provider') or 'livetalking').lower()
    if renderer_provider not in ('livetalking', 'vidu'):
        raise ValueError('renderer.provider 只支持 livetalking 或 vidu')
    server_port = int(server.get('port') or 8795)
    host = str(server.get('host') or '127.0.0.1')
    ui_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    if ':' in ui_host:
        ui_host = f'[{ui_host}]'
    values = [avatar, lt_url, str(lt_port), str(int(lt_local)),
              llm_base or '-', llm_model, str(int(local_mlx)),
              f'http://{ui_host}:{server_port}', renderer_provider]
    if any('\n' in value or '\r' in value for value in values):
        raise ValueError('配置字段不能含换行')
    print('\n'.join(values))
except (ValueError, TypeError, AttributeError) as exc:
    print(f'配置错误：{exc}；请检查 director/config.json。', file=sys.stderr)
    sys.exit(1)
PY
)" || exit 1
CFG=()
while IFS= read -r value; do CFG+=("$value"); done <<< "$CFG_VALUES"
AVATAR_ID="${CFG[0]}"
LT_URL="${CFG[1]}"
LT_PORT="${CFG[2]}"
LT_LOCAL="${CFG[3]}"
LLM_BASE="${CFG[4]}"
LLM_MODEL="${CFG[5]}"
LOCAL_MLX="${CFG[6]}"
DIR_URL="${CFG[7]}"
RENDERER="${CFG[8]}"

if [ "$RENDERER" = "livetalking" ] && [ ! -x "$LT_PY" ]; then
  echo "缺少 LiveTalking 虚拟环境：$LT_PY"
  echo "请先按照 README 运行：bash scripts/setup-mac.sh"
  exit 1
fi

LT_PID=""
LLM_PID=""
DIR_PID=""
TAIL_PID=""
cleanup() {
  trap - EXIT INT TERM
  for pid in "$TAIL_PID" "$DIR_PID" "$LLM_PID" "$LT_PID"; do
    if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
  done
  for pid in "$TAIL_PID" "$DIR_PID" "$LLM_PID" "$LT_PID"; do
    if [ -n "$pid" ]; then wait "$pid" 2>/dev/null || true; fi
  done
  echo "本次启动的服务已停止。已存在的服务继续运行。"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

check_port() {
  "$DIR_PY" - "$1" <<'PY' >/dev/null 2>&1
import sys
import urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=1.5) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}

wait_ready() {
  local label="$1" url="$2" pid="$3" logfile="$4" timeout="$5"
  local deadline=$((SECONDS + timeout))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if check_port "$url"; then echo "    $label 就绪。"; return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$label 启动失败，请检查：$logfile"
      tail -n 30 "$logfile"
      return 1
    fi
    sleep 1
  done
  echo "$label 等待超时，请检查：$logfile"
  tail -n 30 "$logfile"
  return 1
}

if [ "$RENDERER" = "vidu" ]; then
  echo "[1/3] 使用 Vidu S3 组件；启动计费会话需要在控制台手动开播并确认费用。"
elif check_port "$LT_URL/api/admin/sessions"; then
  echo "[1/3] 复用已运行的 LiveTalking。修改形象后需重启原 LiveTalking 进程。"
else
  if [ "$LT_LOCAL" != 1 ]; then
    echo "远程 LiveTalking 尚未就绪；请先在对应主机启动服务。"
    exit 1
  fi
  AVATAR_DIR="$ROOT/LiveTalking/data/avatars/$AVATAR_ID"
  if [ ! -s "$ROOT/LiveTalking/models/wav2lip.pth" ]; then
    echo "缺少模型：LiveTalking/models/wav2lip.pth"
    echo "请按 README 下载上游的 wav2lip256.pth，放入 models 并重命名为 wav2lip.pth。"
    exit 1
  fi
  if [ ! -s "$AVATAR_DIR/coords.pkl" ] || [ ! -d "$AVATAR_DIR/full_imgs" ] || [ ! -d "$AVATAR_DIR/face_imgs" ]; then
    echo "形象素材不完整：$AVATAR_DIR"
    echo "请按 README 准备示例形象，或生成自定义形象并设置 config.json 的 livetalking.avatar_id。"
    exit 1
  fi
  echo "[1/3] 启动 LiveTalking（Wav2Lip，形象 ${AVATAR_ID}）…"
  (
    cd "$ROOT/LiveTalking"
    exec "$LT_PY" app.py --transport webrtc --model wav2lip \
      --avatar_id "$AVATAR_ID" --batch_size 4 --max_session 5 \
      --stun "" --listenport "$LT_PORT"
  ) >"$LT_LOG" 2>&1 &
  LT_PID=$!
  wait_ready LiveTalking "$LT_URL/api/admin/sessions" "$LT_PID" "$LT_LOG" 180
fi

if [ "$LOCAL_MLX" = 1 ]; then
  if check_port "$LLM_BASE/models"; then
    echo "[2/3] 复用本机 MLX LLM。"
  else
    if ! "$DIR_PY" -c 'import mlx_lm.server' >/dev/null 2>&1; then
      echo "缺少本地 LLM 依赖，请运行：bash scripts/setup-mac.sh --mlx"
      echo "也可在 config.json 配置云 LLM / Ollama，或将 llm.base_url/model 留空只测试直接播报。"
      exit 1
    fi
    echo "[2/3] 启动本机 MLX LLM；首次运行需要下载模型，日志：$LLM_LOG"
    "$DIR_PY" -m mlx_lm.server --model "$LLM_MODEL" --host 127.0.0.1 --port 11435 >"$LLM_LOG" 2>&1 &
    LLM_PID=$!
    wait_ready "MLX LLM" "$LLM_BASE/models" "$LLM_PID" "$LLM_LOG" 1800
  fi
else
  echo "[2/3] 当前使用外部 LLM 或尚未配置 LLM，跳过本机 MLX LLM。"
fi

if check_port "$DIR_URL/api/state"; then
  if ! RUNNING_RENDERER="$("$DIR_PY" - "$DIR_URL/api/state" <<'PY'
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=3) as response:
        payload = json.load(response)
    provider = str(payload.get('renderer_provider') or '')
    if provider not in ('livetalking', 'vidu'):
        raise ValueError('renderer_provider missing')
    print(provider)
except Exception as exc:
    print(f'无法读取现有导播服务配置：{exc}', file=sys.stderr)
    sys.exit(1)
PY
  )"; then
    exit 1
  fi
  if [ "$RUNNING_RENDERER" != "$RENDERER" ]; then
    echo "现有导播服务使用 $RUNNING_RENDERER，当前配置选择 $RENDERER。"
    echo "请先关闭旧的导播服务，再重新运行本启动脚本，避免继续使用旧渲染器。"
    exit 1
  fi
  echo "[3/3] 复用已运行的导播服务。"
else
  echo "[3/3] 启动导播服务…"
  "$DIR_PY" "$ROOT/director/server.py" >"$DIR_LOG" 2>&1 &
  DIR_PID=$!
  wait_ready "导播服务" "$DIR_URL/api/state" "$DIR_PID" "$DIR_LOG" 90
fi

echo ""
echo "Mac 本地 AI 数字人直播已就绪（语音模型可能仍在预加载）："
echo "  主播控制台 : $DIR_URL/console"
echo "  竖屏舞台页 : $DIR_URL/stage"
echo "  抖音横屏舞台: $DIR_URL/stage?layout=douyin"
echo "  OBS 透明叠层: $DIR_URL/stage?overlay=1"
echo "  形象管理台 : $LT_URL/avatars.html"
  echo "  按 Ctrl+C 或关闭终端窗口，停止本次启动的服务。"
open "$DIR_URL/console" 2>/dev/null || true

if [ -z "$LT_PID$LLM_PID$DIR_PID" ]; then
  echo "所有服务均已在运行，本次未启动新进程。"
  exit 0
fi
if [ -n "$DIR_PID" ]; then
  tail -f "$DIR_LOG" &
  TAIL_PID=$!
fi
while true; do
  for pid in "$LT_PID" "$LLM_PID" "$DIR_PID"; do
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "服务进程已退出，请检查 director/logs/ 下日志。"
      exit 1
    fi
  done
  sleep 2
done
