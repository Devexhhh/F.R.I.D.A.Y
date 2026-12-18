# F.R.I.D.A.Y. — Local Edition

> *"Fully Responsive Intelligent Digital Assistant for You"*, running entirely on your own machine.

A Tony Stark-inspired voice assistant. No API keys, no cloud bills and no LiveKit. Your voice, memories, notes and files stay on your computer. Only the tools that fetch news, weather or search results go online, and they use free sources that need no key.

| Piece | Local replacement | Was (paid / cloud) |
|-------|-------------------|--------------------|
| Brain (LLM) | **Ollama** (`llama3.1` by default) | Google Gemini 2.5 Flash |
| Eyes (vision) | **Ollama** `gemma3:4b` | — |
| Memory and document search | **Ollama** `nomic-embed-text` + SQLite | Supabase |
| Ears (speech-to-text) | **faster-whisper**, on your NVIDIA GPU when available | Sarvam Saaras v3 |
| Voice (text-to-speech) | **Kokoro-82M** (ONNX), with the Windows voice as a fallback | OpenAI TTS |
| Audio transport | Your mic and speakers directly | LiveKit Cloud + web playground |
| Web search / weather / news | **DuckDuckGo**, **Open-Meteo**, RSS (all free) | stub |

## What she can do

| Feature | Try saying |
|---------|------------|
| **Wake word** — she ignores the room until you say her name, then stays awake for follow-ups | *"Hey FRIDAY, what's the time?"* |
| **Interrupting** — talk over her to cut her off | *"Stop"*, *"Wait"*, or *"Friday, …"* with a new question |
| **Long-term memory** that survives restarts | *"My sister's birthday is on 3 March"* … later … *"When is my sister's birthday?"* |
| **App and PC control** — apps, volume, media, lock, screenshots | *"Open VS Code"*, *"Volume to 30"*, *"Pause the music"*, *"Lock my PC"*, *"Take a screenshot"* |
| **Timers, reminders and alarms**, spoken with a chime when due | *"Timer for 10 minutes"*, *"Remind me to call mom at 9 pm"*, *"Wake me up tomorrow at 7"* |
| **Notes and to-do list** | *"Note that the router password is on the box"*, *"Add milk to my list"*, *"I bought the milk"* |
| **"What's on my screen?"** — looks at your screen with a local vision model | *"What's this error?"*, *"Explain this chart"* |
| **Chat with your files** — PDFs, Word, text and code in `Documents\FRIDAY` | *"What does my rental agreement say about the deposit?"* |
| **Morning briefing** — time, weather, headlines, reminders, to-dos and system health | *"Good morning, Friday"* |
| **Hindi / Hinglish** (`FRIDAY_LANGUAGE=multi`) | *"Kal subah 7 baje mujhe utha dena"*, *"मुंबई में आज मौसम कैसा है?"* |
| **HUD dashboard**: arc reactor wired to live panels: models, schedule, voice pulse, system load, tool roster, activity, to-dos, memory and notes | opens at `http://127.0.0.1:7777/` |
| **GPU speech recognition** on NVIDIA cards (e.g. RTX 3050) | automatic |
| **Starts with Windows**, living in the system tray | `uv run friday_voice --install-startup` |

Plus everything from before: world and finance news, web search, weather, system diagnostics and opening websites.

```
Microphone ─► Whisper (GPU) ─► wake word / stop ─► Ollama LLM ◄──► tool router ─► 28 MCP tools
                                                        │
                                       HUD ◄── events ──┤
                                                        ▼
                                          Kokoro TTS ─► Speakers
```

Replies stream sentence by sentence, so she starts talking before the LLM has finished writing. Each turn the **tool router** gives the model only the handful of tools that fit what you said, which keeps small local models fast and accurate.

---

## Quick start

**1. Prerequisites**

- [Ollama](https://ollama.com/download), running
- [`uv`](https://docs.astral.sh/uv/). It installs the right Python (3.11) for you.
- The models:

```powershell
ollama pull llama3.1
```

```powershell
ollama pull nomic-embed-text
```

```powershell
ollama pull gemma3:4b
```

`nomic-embed-text` (~270 MB) powers memory and document search. `gemma3:4b` (~3.3 GB) is only needed for "what's on my screen".

**2. Install**

With an NVIDIA GPU (adds ~1.2 GB of CUDA libraries for fast, accurate speech recognition):

```powershell
uv sync --extra gpu
```

Without one:

```powershell
uv sync
```

**3. Configure (optional)**

Copy `.env.example` to `.env` and set at least `HOME_CITY` for the morning briefing.

**4. Run**

```powershell
uv run friday_voice
```

The first run downloads the Whisper model and the Kokoro voice (~250–600 MB) into `models/`. Stay quiet for one second while it calibrates the mic, then say **"Hey FRIDAY"**. The HUD opens in your browser.

| Command | What it does |
|---------|-------------|
| `uv run friday_voice` | Hands-free voice conversation, with the HUD |
| `uv run friday_voice --text` | Type your messages; she still speaks |
| `uv run friday_voice --text --mute` | Plain text chat |
| `uv run friday_voice --lang multi` | English + Hindi/Hinglish for this run |
| `uv run friday_voice --model qwen3:4b` | Use a different Ollama model for this run |
| `uv run friday_voice --tray` | Run in the background with a system-tray icon (log in `data/friday.log`) |
| `uv run friday_voice --app` | Desktop app (Windows): the HUD in its own window instead of the browser, plus the tray icon |
| `uv run friday_voice --make-exe` | Build `FRIDAY.exe`, a double-click launcher for the desktop app |
| `uv run friday_voice --no-hud` | Don't start the HUD |
| `uv run friday_voice --list-mics` | List audio devices (set `MIC_DEVICE` in `.env`) |
| `uv run friday_voice --install-startup` | Start in the tray whenever you log in |
| `uv run friday_voice --uninstall-startup` | Undo that |
| `uv run friday` | Run the tools as a standalone MCP server on `http://127.0.0.1:8000/sse`, for other MCP clients. The voice agent does **not** need this. |

**Talking to her:** *"Hey FRIDAY"* wakes her. For `AWAKE_SECONDS` (20) after she answers, follow-ups work without her name. *"Go to sleep"* or *"That's all"* puts her back to sleep. *"Goodbye"* shuts her down; in tray mode it only puts her to sleep, so use the tray menu's **Quit FRIDAY** to exit.

**Desktop app (Windows):** run `uv run friday_voice --make-exe` once, then double-click `FRIDAY.exe` in the project folder (right-click it to pin it to the taskbar or send it to the desktop). It opens the HUD maximized in its own window, using the Edge WebView2 engine built into Windows, with no console and no browser. The **X** button minimizes the window; FRIDAY keeps running. After 20 seconds minimized the window drops the HUD page to free memory (about 450 MB down to about 250 MB), and reloads it with recent activity when you bring it back. Opening `FRIDAY.exe` again brings up the running window. Quit from the tray icon. The exe remembers where this folder and `uv` are, so rebuild it if you move the project.

**The HUD** shows her state in the core of the arc reactor, with a dot-matrix bloom while she thinks, and node lines tying it to the panels around it. On the left: the Ollama models in memory (GPU share and when they unload), today's schedule with a live countdown, and a voice pulse (exchanges, reply time, mic and speech levels). On the right: CPU history with memory, GPU and battery; the tool roster (which groups are ready, in use, or missing a model); and a live activity log. Under the reactor sits your to-do list with **Done** and **Remind 1h** buttons. Three more tabs: **Tasks** shows your to-do list as a board (to do, reminder set, done today, earlier this week), with a box to add to-dos and **Remind 1h** / **Done** buttons. **Schedules** lists every reminder with a countdown (hover one to cancel it), draws today on a 24-hour timeline with a line at the current time, and logs the last 24 hours. **Usage** shows today's replies, tokens, time to first words and tool calls; tokens per model for 14 days; how full the context window is and how much of the model sits on the GPU; and a per-model table. All of it is counted on your PC from your own use; nothing is estimated. The Conversation, Memory and Notes tabs show the full transcript, everything she remembers about you, and your notes. You can type to her from the command bar, press **Stop** to cut her off, and switch between the Cyan, Blue, Ember and Ice palettes. It listens only on `127.0.0.1`, so other devices on your network can't reach it.

---

## Your data

Everything lives in `data/` (git-ignored):

| File | What |
|------|------|
| `memory.db` | Facts she remembers. Ask *"What do you know about me?"* or say *"Forget my coffee preference"*. |
| `reminders.json` | Pending timers, reminders and alarms. Reminders that came due while she was off are read out when she starts. |
| `notes.md`, `todos.json` | Notes and to-do list. Plain files you can edit. |
| `documents.db` | Search index for `DOCS_DIR`. It updates itself when files change. |
| `activity.jsonl` | A journal for the HUD's Schedules page: what you asked, what she answered, the tools she used and the reminders that went off. Kept for 14 days. |
| `usage.json` | Counters for the Usage page: tokens and time per model, replies, tool calls and time to first words, per day. Kept for 60 days. |
| `friday.log` | Console output in tray mode |

Screenshots go to `Pictures\FRIDAY`.

---

## Configuration

Everything is optional; `.env.example` lists every setting with comments. The ones you're most likely to change:

| Setting | Default | Notes |
|---------|---------|-------|
| `HOME_CITY` | *(blank)* | City for the morning briefing's weather |
| `USER_TITLE` | `boss` | How she addresses you |
| `FRIDAY_LANGUAGE` | `en` | `multi` = English + Hindi/Hinglish; uses the multilingual Whisper `small` model |
| `OLLAMA_MODEL` | `llama3.1` | Must support tools; see below |
| `WAKE_WORD` | `true` | `false` = she responds to everything she hears |
| `BARGE_IN` / `BARGE_IN_SENSITIVITY` | `true` / `2.5` | Raise the sensitivity number if her own voice keeps stopping her |
| `WHISPER_MODEL` | *(auto)* | `small.en` on GPU, `base.en` on CPU, `small` in multi mode |
| `KOKORO_VOICE` / `KOKORO_VOICE_HINDI` | `af_heart` / `hf_alpha` | `bf_emma` (British), `am_adam` (male), `hm_omega` (Hindi male) and more |
| `DOCS_DIR` | `~/Documents/FRIDAY` | Folder of files to chat with |
| `MIC_THRESHOLD` | `0` (auto) | Raise it (e.g. `0.02`) if background noise keeps triggering her |
| `NEWS_OPEN_MONITOR` | `true` | Open the live world/finance map after a news briefing |

### Picking a model

On a laptop GPU with about 4 GB of VRAM (e.g. an RTX 3050), `llama3.1` (8B) runs partly on the CPU: expect about 3–6 seconds before she starts speaking. Smaller tool-capable models are faster:

```powershell
ollama pull qwen3:4b
```

Then set `OLLAMA_MODEL=qwen3:4b` (or try `llama3.2:3b`). Reasoning-only models like `deepseek-r1` can't call tools; FRIDAY detects this and continues without tools.

---

## How a few things work

- **Wake word.** There is no off-the-shelf "Hey FRIDAY" model for openWakeWord, so the GPU Whisper model listens for her name instead, with a hint so it spells "Friday" reliably. A sentence like *"Remind me on Friday"* doesn't wake her, because the name has to start or end what you say.
- **Interrupting.** While she talks, the mic needs louder speech (`BARGE_IN_SENSITIVITY` × normal), and anything that matches what she is saying is treated as her own echo. On laptop speakers, say *"Stop"* clearly; **headphones work best**.
- **Honest tools.** Times for reminders are parsed by code, not guessed by the model, and if a reminder can't be set she says so instead of pretending.

## Project structure

```
├── agent_friday.py        # shim → friday.agent
├── server.py              # shim → friday.server
└── friday/
    ├── agent.py           # voice / text loop, wake word, interrupts, reminders (uv run friday_voice)
    ├── brain.py           # Ollama chat + tool calling + system prompt
    ├── router.py          # picks the tools to offer each turn
    ├── memory.py          # long-term memory (SQLite + embeddings)
    ├── documents.py       # index of DOCS_DIR for "chat with files"
    ├── reminders.py       # timers / reminders / alarms + time parsing
    ├── storage.py         # data folder, JSON files, embeddings
    ├── events.py          # event bus that feeds the HUD
    ├── activity.py        # journal + usage counters for the Schedules and Usage tabs
    ├── tray.py            # system-tray icon
    ├── desktop.py         # desktop-app window for the HUD (--app)
    ├── launcher.py        # builds FRIDAY.exe (--make-exe)
    ├── startup.py         # start at login (Windows / macOS / Linux)
    ├── server.py          # builds the FastMCP server with all tools (uv run friday)
    ├── config.py          # all settings, from .env
    ├── hud/               # HUD web server + single-page dashboard (fonts bundled for offline use)
    ├── voice/
    │   ├── audio.py       # mic capture + voice activity detection
    │   ├── stt.py         # faster-whisper (CUDA when available)
    │   ├── tts.py         # Kokoro / system voice, interruptible speech queue
    │   └── wake.py        # wake word, "stop" and echo detection
    ├── tools/             # MCP tools the LLM can call
    │   ├── web.py         # news, search, fetch, weather, open sites
    │   ├── system.py      # time, diagnostics
    │   ├── pc.py          # apps, volume, media keys, lock, screenshots
    │   ├── productivity.py# memory, reminders, notes, to-dos
    │   └── smart.py       # screen vision, document search, morning briefing
    ├── prompts/           # MCP prompt templates
    └── resources/         # MCP resources (friday://info)
```

## Adding a new tool

1. Add a function decorated with `@mcp.tool()` inside a `register(mcp)` function in `friday/tools/`. Give it a clear docstring, because that's what the LLM reads to decide when to use it.
2. If it's a new file, register it in `friday/tools/__init__.py`.
3. Optionally add it to a group in `friday/router.py`, with a few example phrases. Tools that aren't in any group are offered on every turn, which works but makes replies a little slower.

## Troubleshooting

- **"Can't reach Ollama"**: open the Ollama app, or run `ollama serve`.
- **She never wakes up**: check the HUD's mic ring moves when you talk; pick the right device with `--list-mics` and `MIC_DEVICE`. Or set `WAKE_WORD=false`.
- **She responds to background noise**: set `MIC_THRESHOLD=0.02` (or higher).
- **She stops herself mid-sentence**: raise `BARGE_IN_SENSITIVITY` to `4`, use headphones, or set `BARGE_IN=false`.
- **She cuts you off mid-sentence**: raise `SILENCE_SECONDS` to `1.2`.
- **Speech recognition is on CPU** although you have an NVIDIA GPU: run `uv sync --extra gpu`. The boot line `STT` shows which device is used.
- **Memory or document search says it's unavailable**: run `ollama pull nomic-embed-text`.
- **"What's on my screen" fails**: run `ollama pull gemma3:4b`. The first look takes longer while the model loads.
- **"FRIDAY is already running"**: only one copy can run at a time. Quit the one in the tray first.
- **Kokoro fails to download or load**: she falls back to the Windows voice automatically. You can also set `TTS_ENGINE=system`.
- **Slow replies**: use a smaller model (see *Picking a model*).

## Credits

- HUD fonts: [Chakra Petch](https://fonts.google.com/specimen/Chakra+Petch), [Saira Semi Condensed](https://fonts.google.com/specimen/Saira+Semi+Condensed) and [JetBrains Mono](https://www.jetbrains.com/lp/mono/), all under the SIL Open Font License (see `friday/hud/static/fonts/`).
- HUD animations use [Motion](https://motion.dev) (MIT licence), bundled in `friday/hud/static/vendor/` so the HUD works offline.
- Icons: [Phosphor Icons](https://phosphoricons.com) (MIT licence, see `friday/hud/static/vendor/LICENSE-phosphor.md`).
- The "thinking" animation is the Prism Bloom loader from [dotmatrix](https://dotmatrix.zzzzshawn.cloud) by zzzzshawn, ported to plain JavaScript and used here as part of FRIDAY's HUD.
