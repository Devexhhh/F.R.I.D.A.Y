# F.R.I.D.A.Y. — Local Edition

> *"Fully Responsive Intelligent Digital Assistant for You"*, running entirely on your own machine.

A Tony Stark-inspired voice assistant. No API keys, no cloud bills and no LiveKit. Your voice and conversations stay on your computer. Only the tools that fetch news, weather or search results go online, and they use free sources that need no key.

| Piece | Local replacement | Was (paid / cloud) |
|-------|-------------------|--------------------|
| Brain (LLM) | **Ollama** (`llama3.1` by default) | Google Gemini 2.5 Flash |
| Ears (speech-to-text) | **faster-whisper** | Sarvam Saaras v3 |
| Voice (text-to-speech) | **Kokoro-82M** (ONNX), with the Windows voice as a fallback | OpenAI TTS |
| Audio transport | Your mic and speakers directly | LiveKit Cloud + web playground |
| Web search | **DuckDuckGo** (free) | stub |
| Weather | **Open-Meteo** (free) | — |

```
Microphone ─► faster-whisper ─► Ollama LLM ◄──► MCP tools (in-process)
                                    │             ├─ get_world_news / get_world_finance_news   (RSS)
                                    ▼             ├─ search_web / fetch_url                    (DuckDuckGo)
                           Kokoro TTS ─► Speakers ├─ get_weather                               (Open-Meteo)
                                                  ├─ get_system_status / get_current_time      (local)
                                                  └─ open_website / open_world_monitor / ...   (browser)
```

Replies are streamed sentence by sentence, so FRIDAY starts talking before the LLM has finished writing.

---

## Quick start

**1. Prerequisites**

- [Ollama](https://ollama.com/download), running
- [`uv`](https://docs.astral.sh/uv/). It installs the right Python (3.11) for you.
- A model that supports tool calling:

```powershell
ollama pull llama3.1
```

**2. Install**

```powershell
uv sync
```

**3. Run**

```powershell
uv run friday_voice
```

The first voice run downloads the Whisper model (~150 MB) and the Kokoro voice (~115 MB) into `models/`. After that it works offline, except for tools that need the internet. Stay quiet for one second while it calibrates the mic, then just talk. Say **"goodbye"** or press Ctrl+C to stop.

Other modes:

| Command | What it does |
|---------|-------------|
| `uv run friday_voice` | Hands-free voice conversation |
| `uv run friday_voice --text` | Type your messages; FRIDAY still speaks |
| `uv run friday_voice --text --mute` | Plain text chat |
| `uv run friday_voice --model qwen3` | Use a different Ollama model for this run |
| `uv run friday_voice --list-mics` | List audio devices (set `MIC_DEVICE` in `.env`) |
| `uv run friday` | Run the tools as a standalone MCP server on `http://127.0.0.1:8000/sse`, for other MCP clients. The voice agent does **not** need this. |

Try saying: *"Brief me"*, *"How are the markets?"*, *"What's the weather in Mumbai?"*, *"Run a diagnostic"*, *"Search for the latest SpaceX launch"*, *"Open YouTube"*.

---

## Configuration

Everything is optional. Copy `.env.example` to `.env` and change what you need.

| Setting | Default | Notes |
|---------|---------|-------|
| `OLLAMA_MODEL` | `llama3.1` | Must support tools. `qwen3:8b` or `qwen2.5:7b` follow tool instructions more reliably. |
| `WHISPER_MODEL` | `base.en` | `tiny.en` is faster; `small.en` is more accurate. |
| `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `cpu` / `int8` | `cuda` / `float16` for an NVIDIA GPU (needs cuBLAS + cuDNN 9) |
| `TTS_ENGINE` | `kokoro` | `system` = Windows built-in voice (no download), `none` = silent |
| `KOKORO_VOICE` | `af_heart` | Also `af_bella`, `af_nicole`, `bf_emma` (British), `am_adam` (male), and more |
| `TTS_SPEED` | `1.1` | |
| `USER_TITLE` | `boss` | How FRIDAY addresses you |
| `MIC_THRESHOLD` | `0` (auto) | Raise it (e.g. `0.02`) if background noise keeps triggering FRIDAY |
| `SILENCE_SECONDS` | `0.8` | How long a pause ends your turn |

### Picking a model

On a laptop GPU with about 4 GB of VRAM (e.g. an RTX 3050), an 8B model runs partly on the CPU. Expect roughly 1–3 seconds before the first word. Smaller tool-capable models such as `qwen3:4b` or `llama3.2:3b` respond faster but are less sharp. Reasoning-only models like `deepseek-r1` can't call tools; FRIDAY detects this and continues without tools.

---

## Project structure

```
├── agent_friday.py        # shim → friday.agent
├── server.py              # shim → friday.server
└── friday/
    ├── agent.py           # voice / text loop (uv run friday_voice)
    ├── brain.py           # Ollama chat + tool calling + system prompt
    ├── server.py          # builds the FastMCP server with all tools (uv run friday)
    ├── config.py          # all settings, from .env
    ├── voice/
    │   ├── audio.py       # mic capture + voice activity detection
    │   ├── stt.py         # faster-whisper
    │   └── tts.py         # Kokoro / system voice, background speech queue
    ├── tools/             # MCP tools the LLM can call
    │   ├── web.py         # news, search, fetch, weather, open sites
    │   └── system.py      # time, diagnostics
    ├── prompts/           # MCP prompt templates
    └── resources/         # MCP resources (friday://info)
```

## Adding a new tool

1. Add a function decorated with `@mcp.tool()` inside a `register(mcp)` function in `friday/tools/`. Give it a clear docstring, because that's what the LLM reads to decide when to use it.
2. If it's a new file, register it in `friday/tools/__init__.py`.

The voice agent offers it to the model automatically the next time it starts.

## Troubleshooting

- **"Can't reach Ollama"**: open the Ollama app, or run `ollama serve`.
- **FRIDAY responds to background noise**: set `MIC_THRESHOLD=0.02` (or higher) in `.env`.
- **FRIDAY cuts you off mid-sentence**: raise `SILENCE_SECONDS` to `1.2`.
- **Kokoro fails to download or load**: FRIDAY falls back to the Windows voice automatically. You can also set `TTS_ENGINE=system`.
- **Slow replies**: try a smaller model, or `WHISPER_MODEL=tiny.en`.
