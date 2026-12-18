"""
FRIDAY — fully local voice assistant.

  Microphone ─► faster-whisper ─► wake word ─► Ollama LLM ◄─► MCP tools (in-process)
                                                   │
                                                   ▼
                                  Kokoro TTS ─► Speakers        HUD (browser) ◄── event bus

Run:
  uv run friday_voice                 hands-free: "Hey FRIDAY, ..."
  uv run friday_voice --text          type instead of talking (she still speaks)
  uv run friday_voice --tray          background mode with a system-tray icon
  uv run friday_voice --app           the HUD in its own window plus a tray icon (what FRIDAY.exe runs)
  uv run friday_voice --make-exe      build FRIDAY.exe, a double-click launcher for --app
  uv run friday_voice --install-startup   start FRIDAY (tray mode) when you log in
"""

import argparse
import asyncio
import contextlib
import logging
import os
import random
import sys
import threading
import time
import webbrowser

from friday import activity, reminders
from friday.brain import FridayBrain
from friday.config import config
from friday.events import bus
from friday.server import build_server
from friday.voice.wake import STOP, is_interrupt, parse_wake

EXIT_WORDS = {"exit", "quit", "goodbye", "bye", "good bye", "shut down", "power down", "goodnight", "good night"}
SLEEP_WORDS = {"go to sleep", "that's all", "thats all", "that is all", "sleep", "stand by", "standby", "dismissed"}
ACKS = ["Yes, {t}?", "I'm here, {t}.", "Go ahead, {t}.", "Standing by, {t}."]

CYAN, DIM, YELLOW, RED, RESET = "\033[96m", "\033[2m", "\033[93m", "\033[91m", "\033[0m"
log = logging.getLogger("friday")


def _plain(text: str) -> str:
    return text.lower().strip(" .!?,").replace("friday", "").strip(" ,")


class Friday:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.voice = not args.text
        self.tray = args.tray
        self.inputs: asyncio.Queue = asyncio.Queue()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.awake_until = 0.0
        self.listening = True          # tray: pause/resume the mic
        self.stopping = threading.Event()
        self.speaker = None
        self.show_window = None        # set in app mode: brings the HUD window up
        self.brain: FridayBrain | None = None
        self.mic = self.stt = None
        self._spoke_this_turn = False
        self._first_word_at: float | None = None

    # --- output ---------------------------------------------------------------------

    def say(self, sentence: str) -> None:
        from friday.voice.tts import tidy
        sentence = tidy(sentence)
        if not sentence:
            return
        print(f"{CYAN}FRIDAY{RESET} {sentence}", flush=True)
        bus.publish("friday", text=sentence)
        if not self._spoke_this_turn:
            self._spoke_this_turn = True
            self._first_word_at = time.time()
            bus.publish("state", state="speaking")
        self.speaker.say(sentence)

    def info(self, text: str) -> None:
        print(f"{DIM}  {text}{RESET}", flush=True)

    def submit(self, source: str, text: str) -> None:
        """Thread-safe: hand an input to the main loop."""
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.inputs.put_nowait, (source, text))

    def _idle_state(self) -> str:
        if not self.listening:
            return "paused"
        if self.voice and config.WAKE_WORD and time.time() >= self.awake_until:
            return "sleeping"
        return "listening"

    def _wake(self) -> None:
        self.awake_until = time.time() + config.AWAKE_SECONDS

    # --- startup ----------------------------------------------------------------------

    async def boot(self) -> None:
        print(f"{CYAN}F.R.I.D.A.Y.{RESET} {DIM}local edition — booting up{RESET}")
        server = build_server()
        if not config.DEBUG:  # keep the console clean
            logging.getLogger().setLevel(logging.WARNING)
            for noisy in ("httpx", "primp", "ddgs", "mcp", "faster_whisper"):
                logging.getLogger(noisy).setLevel(logging.WARNING)
            logging.getLogger("phonemizer").setLevel(logging.ERROR)  # harmless Hindi/English word-count notices

        activity.prune()
        bus.sink = activity.record_event  # the journal behind the HUD's Schedules page
        self.brain = FridayBrain(config, server)
        await self.brain.start()
        self.brain.on_tool = lambda name, args: (self.info(f"» {name} {args or ''}"),
                                                 bus.publish("tool", name=name, args=args),
                                                 activity.record_tool())
        self.info(f"LLM    {config.OLLAMA_MODEL} via Ollama ({len(self.brain.tools or [])} tools)")

        if self.args.mute:
            config.TTS_ENGINE = "none"
        from friday.voice.tts import Speaker
        self.speaker = Speaker(config, on_audio=lambda env, fps: bus.publish("audio", env=env, fps=fps))
        voice_name = type(self.speaker.engine).__name__.replace("Engine", "")
        self.info(f"TTS    {voice_name}{' (Hindi/Hinglish)' if config.multilingual else ''}")

        if self.voice:
            from friday.voice.audio import Microphone
            from friday.voice.stt import WhisperSTT
            self.info("STT    loading Whisper (first run downloads it) ...")
            self.stt = await asyncio.to_thread(WhisperSTT, config)
            self.info(f"STT    whisper {self.stt.model_name} on {self.stt.device.upper()}")
            self.mic = Microphone(config.MIC_DEVICE, config.MIC_THRESHOLD, config.SILENCE_SECONDS,
                                  config.MAX_UTTERANCE_SECONDS, config.BARGE_IN_SENSITIVITY)
            self.mic.start()
            self.info("MIC    calibrating — stay quiet for a second ...")
            threshold = await asyncio.to_thread(self.mic.calibrate)
            self.info(f"MIC    speech threshold {threshold:.4f}")
            threading.Thread(target=self._voice_loop, daemon=True, name="friday-mic").start()
            if config.WAKE_WORD:
                self.info(f"WAKE   say \"Hey FRIDAY\" — follow-ups work without it for {config.AWAKE_SECONDS:.0f}s")
        else:
            threading.Thread(target=self._stdin_loop, daemon=True, name="friday-stdin").start()

    # --- input threads ----------------------------------------------------------------

    def _voice_loop(self) -> None:
        def speaking() -> bool:
            return self.speaker.recently_active(0.4)

        def level(value: float) -> None:
            bus.publish("mic", level=round(value, 4))

        while not self.stopping.is_set():
            try:
                audio, barge = self.mic.listen(speaking, level, self.stopping.is_set)
                if audio is None or not self.listening:
                    continue
                if barge and not config.BARGE_IN:
                    continue
                if not barge:
                    bus.publish("state", state="transcribing")
                text = self.stt.transcribe(audio)
                if text:
                    self.submit("barge" if barge else "voice", text)
                elif not barge:
                    bus.publish("state", state=self._idle_state())
            except Exception as exc:
                log.exception("voice input error")
                self.info(f"! mic error: {exc}")
                time.sleep(1)

    def _stdin_loop(self) -> None:
        while not self.stopping.is_set():
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                self.submit("quit", "")
                return
            if line.strip():
                self.submit("text", line.strip())

    # --- background tasks -------------------------------------------------------------

    async def _reminder_loop(self) -> None:
        while True:
            for item in reminders.due():
                late = time.time() - item["due"] > 120
                msg = item["message"]
                if item["kind"] == "timer":
                    line = f"{config.USER_TITLE.capitalize()}, your timer is done."
                elif item["kind"] == "alarm":
                    line = f"{config.USER_TITLE.capitalize()}, it's {time.strftime('%I:%M %p').lstrip('0')}. Your alarm."
                else:
                    line = f"{config.USER_TITLE.capitalize()}, reminder: {msg}."
                if late:  # FRIDAY wasn't running when it was due
                    line = f"While you were away, I had a reminder for you: {msg}."
                bus.publish("reminder", text=msg, kind=item["kind"])
                self.speaker.chime()
                self.say(line)
                self._wake()
            await asyncio.sleep(1)

    # --- conversation -------------------------------------------------------------------

    async def run_turn(self, text: str) -> None:
        self._spoke_this_turn = False
        self._first_word_at = None
        started = time.time()
        interrupted = False
        bus.publish("state", state="thinking")
        task = asyncio.create_task(self.brain.ask(text, self.say))
        deferred: list[tuple[str, str]] = []
        follow_up = None

        while not (task.done() and not self.speaker.busy):
            try:
                source, heard = await asyncio.wait_for(self.inputs.get(), 0.1)
            except asyncio.TimeoutError:
                continue
            if source in ("voice", "barge"):
                hit, cmd = is_interrupt(heard, self.speaker.spoken_text())
            elif source in ("text", "hud"):
                hit, cmd = bool(STOP.fullmatch(heard.strip(" .!?").lower())), ""
                if not hit:
                    deferred.append((source, heard))  # answer it after this turn
            else:  # quit
                hit, cmd = True, ""
                deferred.append((source, heard))
            if hit:
                self.speaker.stop()
                task.cancel()
                interrupted = True
                self.info("— interrupted —")
                bus.publish("info", text="interrupted")
                follow_up = cmd or None
                break

        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.exception("LLM error")
            self.say(f"Something went wrong on my end, {config.USER_TITLE}. {exc}")
            await asyncio.to_thread(self.speaker.wait)

        first = self._first_word_at - started if self._first_word_at else None
        try:
            activity.record_turn(first, time.time() - started, interrupted)
        except Exception:
            log.debug("couldn't record usage", exc_info=True)
        for item in deferred:
            self.inputs.put_nowait(item)
        self._wake()
        if follow_up:
            self.user_line(follow_up)
            await self.run_turn(follow_up)
        bus.publish("state", state=self._idle_state())

    def user_line(self, text: str) -> None:
        print(f"\r{YELLOW}You{RESET} {text}", flush=True)
        bus.publish("user", text=text)

    async def handle(self, source: str, text: str) -> bool:
        """Process one input. Returns False when FRIDAY should shut down."""
        if source == "quit":
            return False
        if source in ("voice", "barge"):
            if source == "barge":  # arrived after she stopped talking: only act on a direct address
                hit, cmd = is_interrupt(text, self.speaker.spoken_text())
                if not (hit and cmd):
                    return True
                text, source = cmd, "voice"
            woke, command = parse_wake(text)
            awake = time.time() < self.awake_until
            if config.WAKE_WORD and not woke and not awake:
                self.info(f"(asleep) heard: {text}")
                bus.publish("state", state=self._idle_state())
                return True
            self.user_line(text)
            if woke and not command:
                self.say(random.choice(ACKS).format(t=config.USER_TITLE))
                await asyncio.to_thread(self.speaker.wait)
                self._wake()
                bus.publish("state", state="listening")
                return True
            text = command if woke else text
        elif source == "hud":
            self.user_line(text)
        else:  # typed in the console: already visible there, just show it on the HUD
            bus.publish("user", text=text)

        plain = _plain(text)
        # Nothing to interrupt: just hush any speech (e.g. a reminder). A bare "pause" still goes to the LLM (media).
        if plain != "pause" and STOP.fullmatch(text.strip(" .!?").lower()):
            self.speaker.stop()
            bus.publish("state", state=self._idle_state())
            return True
        if plain in EXIT_WORDS:
            if self.tray:  # in background mode "goodbye" just puts her to sleep
                self.awake_until = 0
                self.say(f"Standing by, {config.USER_TITLE}.")
                return True
            self.say(f"Powering down. Standing by, {config.USER_TITLE}.")
            await asyncio.to_thread(self.speaker.wait)
            return False
        if plain in SLEEP_WORDS:
            self.say(f"Standing by, {config.USER_TITLE}.")
            await asyncio.to_thread(self.speaker.wait)
            self.awake_until = 0
            bus.publish("state", state=self._idle_state())
            return True

        await self.run_turn(text)
        return True

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        bus.bind(self.loop)
        hud = None
        if config.HUD and not self.args.no_hud:
            from friday.hud.server import start_hud
            hud = await start_hud(self)
        await self.boot()
        if self.tray:
            from friday.tray import start_tray
            start_tray(self)

        reminder_task = asyncio.create_task(self._reminder_loop())
        self.info("Say or type 'goodbye' to exit. Ctrl+C also works.\n")

        self._spoke_this_turn = False
        hour = time.localtime().tm_hour
        part = ("you're up late" if hour >= 22 or hour < 4 else "good morning" if hour < 12
                else "good afternoon" if hour < 17 else "good evening")
        await self.brain.instruct(
            f"[Session started. Greet the user in one short sentence: it's {part}. Address them as "
            f"{config.USER_TITLE}. Don't state a clock time or date. Don't use tools.]", self.say)
        await asyncio.to_thread(self.speaker.wait)
        self._wake()
        bus.publish("state", state=self._idle_state())
        if not self.voice:
            print(f"{YELLOW}You{RESET} ", end="", flush=True)

        try:
            while True:
                source, text = await self.inputs.get()
                if not await self.handle(source, text):
                    break
                if not self.voice and source in ("text", "hud"):
                    print(f"{YELLOW}You{RESET} ", end="", flush=True)
        finally:
            self.stopping.set()
            reminder_task.cancel()
            if self.mic:
                self.mic.close()
            bus.publish("state", state="offline")
            if hud:
                from friday.hud.server import stop_hud
                await stop_hud(hud)


def _single_instance_lock():
    """Hold an OS lock on data/friday.lock as the 'already running' lock.

    The OS releases it when the process ends, even after a crash, so a leftover file never blocks a start.
    (This used to be a localhost port, but other programs can hold any port: ASUS Armoury Crate sits on 7778.)
    """
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    f = open(config.DATA_DIR / "friday.lock", "a+b")
    try:
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="FRIDAY — local voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--mute", action="store_true", help="don't speak replies (text only)")
    parser.add_argument("--model", help=f"Ollama model to use (default: {config.OLLAMA_MODEL})")
    parser.add_argument("--lang", choices=["en", "multi"], help="en = English, multi = English + Hindi/Hinglish")
    parser.add_argument("--tray", action="store_true", help="run in the background with a system-tray icon")
    parser.add_argument("--app", action="store_true",
                        help="desktop app: the HUD in its own window (closing it minimizes) plus a tray icon")
    parser.add_argument("--make-exe", action="store_true", help="build FRIDAY.exe, which starts the desktop app")
    parser.add_argument("--no-hud", action="store_true", help="don't start the HUD dashboard")
    parser.add_argument("--list-mics", action="store_true", help="list audio devices and exit")
    parser.add_argument("--install-startup", action="store_true", help="start FRIDAY automatically when you log in")
    parser.add_argument("--uninstall-startup", action="store_true", help="remove the auto-start entry")
    args = parser.parse_args()

    if os.name == "nt":
        os.system("")  # enable ANSI colours in older Windows consoles
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8", errors="replace")  # Hindi + symbols in the console

    if args.install_startup or args.uninstall_startup:
        from friday import startup
        print(startup.install() if args.install_startup else startup.uninstall())
        return
    if args.make_exe:
        from friday import launcher
        try:
            print(launcher.build())
        except RuntimeError as exc:
            print(f"! {exc}")
            sys.exit(1)
        return
    if args.app:
        args.tray = True  # tray icon, log file, "goodbye" = sleep
        args.no_hud = False
        config.HUD = True
    if args.list_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.model:
        config.OLLAMA_MODEL = args.model
    if args.lang:
        config.LANGUAGE = args.lang
    if args.tray or not sys.stdout or not sys.stdout.isatty():
        global CYAN, DIM, YELLOW, RED, RESET
        CYAN = DIM = YELLOW = RED = RESET = ""  # no colour codes in logs / pipes
    if args.tray:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        log_file = open(config.DATA_DIR / "friday.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log_file

    logging.basicConfig(level=logging.DEBUG if config.DEBUG else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    lock = _single_instance_lock()
    if lock is None and args.app:
        from friday import desktop
        answer = desktop.ask_running_copy_to_show()
        if answer != "shown":
            desktop.message_box("FRIDAY is already running in the system tray without its window. "
                                "Quit it from the tray icon, then open FRIDAY again.")
        sys.exit(0 if answer == "shown" else 1)
    if lock is None:
        print(f"{YELLOW}!{RESET} FRIDAY is already running (check the system tray). Close it first.")
        sys.exit(1)

    code = 0
    try:
        if args.app:
            from friday import desktop
            code = desktop.run(Friday(args))
        else:
            asyncio.run(Friday(args).run())
            print(f"{DIM}FRIDAY offline.{RESET}")
    except KeyboardInterrupt:
        print(f"\n{DIM}FRIDAY offline.{RESET}")
    except RuntimeError as exc:
        print(f"\n{YELLOW}!{RESET} {exc}")
        code = 1
    finally:
        lock.close()
    # Background threads may be blocked on the keyboard, mic or audio device; a normal
    # interpreter shutdown would wait on (or crash in) them. Everything is saved, so exit now.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
