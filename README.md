# Wyoming Sherpa-ONNX ASR Server

基于 Wyoming 协议的离线 ASR 服务，支持 `Qwen3-ASR`（`0.6B` / `1.7B`）与 `SenseVoice-Small`（中/粤/英/日/韩），并内置固定窗口声纹门控与 GTCRN 降噪能力。

[English README](./README.en.md)

## 核心特性

- 支持多离线中文 / 多语种 ASR 模型：
  - `Qwen3-ASR`（`0.6B` / `1.7B` int8，支持热词）
  - `SenseVoice-Small`（`2024-07-17` int8，中/粤/英/日/韩，低内存极速推理，内置标点与数字规整 ITN）
- 默认关闭声纹门控（多说话人目录注册，可按需开启）
- 默认开启 GTCRN 降噪
- 自动下载缺失模型（Qwen3-ASR 来自 ModelScope，SenseVoice / 声纹 / 降噪来自 sherpa-onnx release，支持自定义下载地址）
- 单次音频上限 30 秒

## 处理链路

`Audio -> (可选)GTCRN降噪 -> 固定窗口声纹门控 -> ASR (Qwen3-ASR / SenseVoice-Small)`

## 已知问题与背景说明

当前我们在真实家庭语音场景里遇到两类已知问题，先说明清楚，避免误判为配置错误：

1. 声纹门控后的“有效语音拼接”仍缺少成熟算法
- 现状：固定窗口门控会出现“中间段被拒绝、首尾段通过”的情况。
- 问题：如何把这些离散通过段做更精确的时序重建，并稳定送入 ASR（避免丢词/断词），目前项目内还没有足够成熟的算法实现。
- 结论：这一块需要社区进一步贡献更稳健的门控后处理算法（如更强的时序平滑/对齐策略）。

2. HA 侧暂不支持由 STT 服务主动停止麦克风采集
- 现状：即使服务端已经判定后续音频段被拒绝，HA 语音助手通常仍会继续收听到会话结束。
- 表现：日志中会看到大量 rejected 片段，但客户端麦克风不会被 STT 服务端直接停掉。
- 结论：这属于 HA/Wyoming 客户端能力边界，需要 HA 侧协议与实现支持“服务端触发停采”能力后才能根治。

## 快速开始（Python）

```bash
git clone https://github.com/duanyudan86/wyoming-sherpa-onnx.git
cd wyoming-sherpa-onnx
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_server.py
```

常用命令：

```bash
python run_server.py --debug
python run_server.py --model-name sense-voice-small
python run_server.py --model-name sherpa-onnx-qwen3-asr-1.7B-int8
python run_server.py --hotwords "儿童房,台灯"
```

## 快速开始（Docker）

```bash
git clone https://github.com/duanyudan86/wyoming-sherpa-onnx.git
cd wyoming-sherpa-onnx
docker compose up -d --build
docker compose logs -f
```

`docker-compose.yml` 包含两个相互隔离的独立容器服务，也可按需单独启动：
- **ASR 服务**（`wyoming-sherpa-onnx`，端口 `10300`）：`docker compose up -d --build wyoming-sherpa-onnx`
- **TTS 服务**（`wyoming-moss-tts`，端口 `10200`）：`docker compose up -d --build wyoming-moss-tts`

默认挂载：
- `${HOME}/data/models -> /app/data/models`（ASR 与 TTS 共享模型缓存根目录）
- `${HOME}/data/speaker_refs -> /data/speaker_refs`（ASR 声纹参考目录）
- `${HOME}/data/tts_voices -> /data/tts_voices`（TTS 自定义克隆参考音频目录）

## 模型与目录规则

### 1) ASR 模型

- 默认：`sherpa-onnx-qwen3-asr-0.6B-int8`（简写 `qwen3-asr-0.6b`）
- 可选：`sherpa-onnx-qwen3-asr-1.7B-int8`（简写 `qwen3-asr-1.7b`）
- 可选：`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`（简写 `sense-voice-small` / `sense-voice`）
- 通过 `MODEL_NAME`（或 `--model-name`）切换，支持用 `MODEL_DIR` / `MODEL_URL` 覆盖默认目录或下载镜像地址
- 目录自动映射：
  - `data/models/sherpa-onnx-qwen3-asr-0.6B-int8`
  - `data/models/sherpa-onnx-qwen3-asr-1.7B-int8`
  - `data/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17`

模型选型建议：
- `sherpa-onnx-qwen3-asr-0.6B-int8`：默认推荐，语义理解和热词支持好，适合常规主机/Mini PC。
- `sherpa-onnx-qwen3-asr-1.7B-int8`：更高识别上限，但 CPU/内存开销更高。
- `sense-voice-small`：模型仅 ~228 MB（压缩包 ~155 MB），非自回归极速响应（CPU RTF 通常 `< 0.1`），支持普通话/粤语/英/日/韩及内置 ITN 标点，特别适合树莓派/NAS/低功耗主机（注：不原生支持 `--hotwords`）。

### 2) 声纹模型

通过 `SPEAKER_MODEL_NAME`（或 `--speaker-model-name`）选择：
- `wespeaker-zh-cnceleb-resnet34`（中文，默认）
- `wespeaker-en-voxceleb-resnet34`（英文）
- `3dspeaker-campplus-zh-en`（中英多语）

说明：
- `SPEAKER_MODEL_FILE` 为可选覆盖项
- 声纹模型目录默认固定：`data/models/speaker`

### 3) 降噪模型

通过 `DENOISE_MODEL_NAME`（或 `--denoise-model-name`）选择：
- `gtcrn-simple`（默认）

说明：
- `DENOISE_MODEL_FILE` 为可选覆盖项
- 降噪模型目录默认固定：`data/models/denoise`

## 多说话人注册规则

注册目录必须是：

```text
data/speaker_refs/<speaker_id>/*.wav
```

示例：

```text
data/speaker_refs/alice/a1.wav
data/speaker_refs/alice/a2.wav
data/speaker_refs/bob/b1.wav
```

注意：
- `data/speaker_refs` 根目录下的 `*.wav` 会被忽略
- 启动时会给出忽略告警

## 默认配置

- `SPEAKER_GATE=false`
- `SPEAKER_THRESHOLD=0.40`
- `DENOISE=true`
- `HOTWORDS=""`
- `ZEROCONF=false`

## 下载与校验逻辑

ASR / 声纹 / 降噪三类模型采用统一逻辑：

- 启动时先校验目标模型文件是否存在且可用
- 存在则跳过下载（不会重复下载）
- 缺失时按当前配置的模型名/文件名自动下载
- 下载完成后再次校验，校验失败则启动失败并打印下载地址

## 参数与环境变量（速查）

| 功能 | CLI 参数 | 环境变量 | 默认值 |
|---|---|---|---|
| 监听地址 | `--host` | `HOST` | `0.0.0.0` |
| 监听端口 | `--port` | `PORT` | `10300` |
| 模型名 | `--model-name` | `MODEL_NAME` | `sherpa-onnx-qwen3-asr-0.6B-int8` |
| 模型目录覆盖 | `--model-dir` | `MODEL_DIR` | 按模型名自动映射 |
| 模型下载地址覆盖 | `--model-url` | `MODEL_URL` | 按模型默认地址 |
| 自动下载 | `--auto-download/--no-auto-download` | `AUTO_DOWNLOAD` | `true` |
| 调试日志 | `--debug` | `DEBUG` | `false` |
| 热词（Qwen3-ASR） | `--hotwords` | `HOTWORDS` | 空 |
| SenseVoice 语言提示 | `--sense-voice-language` | `SENSE_VOICE_LANGUAGE` | CLI 默认空（自动检测），Compose 默认 `zh` |
| SenseVoice ITN/标点 | `--sense-voice-itn/--no-sense-voice-itn` | `SENSE_VOICE_USE_ITN` | `true` |
| 声纹门控开关 | `--speaker-gate/--no-speaker-gate` | `SPEAKER_GATE` | `false` |
| 声纹阈值 | `--speaker-threshold` | `SPEAKER_THRESHOLD` | `0.40` |
| 声纹模型名 | `--speaker-model-name` | `SPEAKER_MODEL_NAME` | `wespeaker-zh-cnceleb-resnet34` |
| 声纹模型文件覆盖 | `--speaker-model-file` | `SPEAKER_MODEL_FILE` | 空 |
| 声纹模型目录覆盖 | `--speaker-model-dir` | `SPEAKER_MODEL_DIR` | `data/models/speaker` |
| 声纹参考目录 | `--speaker-reference-dir` | `SPEAKER_REFERENCE_DIR` | `data/speaker_refs` |
| 声纹参考文件覆盖 | `--speaker-reference-wavs` | `SPEAKER_REFERENCE_WAVS` | 空（自动扫描目录） |
| 降噪开关 | `--denoise/--no-denoise` | `DENOISE` | `true` |
| 降噪模型名 | `--denoise-model-name` | `DENOISE_MODEL_NAME` | `gtcrn-simple` |
| 降噪模型文件覆盖 | `--denoise-model-file` | `DENOISE_MODEL_FILE` | 空 |
| 降噪模型目录覆盖 | 无 | `DENOISE_MODEL_DIR` | `data/models/denoise` |

## 上游引用

本项目直接引用或依赖的上游仓库/资源：

- sherpa-onnx: https://github.com/k2-fsa/sherpa-onnx
- Wyoming Protocol: https://github.com/OHF-Voice/wyoming
- MOSS-TTS-Nano: https://github.com/OpenMOSS/MOSS-TTS-Nano
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR
- SenseVoice: https://github.com/FunAudioLLM/SenseVoice
- ModelScope Qwen3-ASR ONNX: https://www.modelscope.cn/models/zengshuishui/Qwen3-ASR-onnx/files
- WeSpeaker: https://github.com/wenet-e2e/wespeaker
- 3D-Speaker: https://github.com/modelscope/3D-Speaker

## 独立 Wyoming TTS 服务（MOSS-TTS-Nano 纯 ONNX CPU）

本项目同时提供基于 [OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) 的离线 Wyoming TTS 独立容器服务（Apache-2.0，纯 `onnxruntime` CPU 推理，无 PyTorch 依赖）：

- **流式低延迟**：支持传统 `synthesize` 与 Home Assistant 流式 `synthesize-start/chunk/stop`，默认关闭 ONNX Runtime 多会话自旋并仅常驻 4 个流式推理图以降低 CPU 争抢和内存占用。
- **单声道与采样率适配**：默认输出 **24 kHz 单声道 16-bit PCM**（兼容 Home Assistant 与 ESPHome 语音卫星），可通过 `TTS_OUTPUT_SAMPLE_RATE`（`16000` / `22050` / `24000` / `48000`）和 `TTS_OUTPUT_CHANNELS`（`1` 或 `2`）调整。
- **内置音色 + 自定义参考音频零样本克隆**：
  - 内置 18 种多语种音色（默认 `Junhao` 等）。
  - 如需克隆自定义音色，只需将 3–12 秒清晰人声 WAV 放入 `${HOME}/data/tts_voices/`（支持 `<voice_name>.wav` 或 `<voice_name>/*.wav` 两种结构，任意常见采样率与单/双声道均自动重采样适配）。
  - 编码后的音色特征会自动缓存在 `${HOME}/data/models/moss-tts-nano/.voice_cache/`，编码完成后自动释放编码器内存；运行期间新增 `.wav` 后在 Home Assistant 重新加载 Wyoming 集成即可识别。
- **自动下载模型**：默认从 ModelScope 拉取 `openmoss/MOSS-TTS-Nano-100M-ONNX` 与 `openmoss/MOSS-Audio-Tokenizer-Nano-ONNX`（失败自动回退 Hugging Face）。

Python 本地启动示例：

```bash
pip install -r requirements-tts.txt
python run_tts_server.py --port 10200 --output-channels 1 --output-sample-rate 24000
```

Home Assistant 接入：在 **设置 -> 设备与服务 -> 添加集成 -> Wyoming Protocol** 中填写服务主机 IP 和端口 `10200`，即可在 Assist 语音助手中选用 MOSS-TTS-Nano 及自定义音色。

| TTS 功能 | CLI 参数 | 环境变量 | 默认值 |
|---|---|---|---|
| 监听端口 | `--port` | `PORT` | `10200` |
| 模型目录 | `--model-dir` | `TTS_MODEL_DIR` | `data/models/moss-tts-nano` |
| 下载源 | `--download-source` | `TTS_DOWNLOAD_SOURCE` | `auto`（ModelScope 优先，回退 HF） |
| 自定义参考音色目录 | `--voices-dir` | `TTS_VOICES_DIR` | `data/tts_voices` |
| 默认音色 | `--default-voice` | `TTS_DEFAULT_VOICE` | 空（优先首个自定义音色，否则 `Junhao`） |
| 输出采样率 | `--output-sample-rate` | `TTS_OUTPUT_SAMPLE_RATE` | `24000` |
| 输出声道数 | `--output-channels` | `TTS_OUTPUT_CHANNELS` | `1`（单声道） |
| 推理线程数 | `--num-threads` | `NUM_THREADS` | `2`（建议 `2`–`4`） |
| 关闭 ORT 自旋 | `--allow-spinning/--no-allow-spinning` | `TTS_ALLOW_SPINNING` | `false` |
| 轻量文本规范化 | `--normalize-text/--no-normalize-text` | `TTS_NORMALIZE_TEXT` | `true` |
| 流式文本合成 | `--streaming/--no-streaming` | `TTS_STREAMING` | `true` |

## 可选的英语 Fourier 模型

运行 `python run_server.py --model-name oruk-fourier-2b --no-denoise --no-speaker-gate` 可从 [Oruk](https://huggingface.co/oruk/oruk-fourier-2b) 下载指定版本的 2.41 GB INT8 模型。完成首次设置后，可添加 `--no-auto-download` 离线运行。已有模型时，可用 `--model-dir` 指定含三个 ONNX 文件、两个外部权重文件和 tokenizer 的目录。

在 Home Assistant 中添加 **Wyoming Protocol** 集成，输入此服务所在主机的地址和端口 **10300**，并在语音助手中选择此英语模型。模型权重使用 CC BY-NC 4.0 许可证，需署名；托管、API 服务或商业部署需另获 Oruk 授权。
