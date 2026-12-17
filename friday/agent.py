"""
FRIDAY — fully local voice assistant.

  Microphone ─► faster-whisper (STT) ─► Ollama LLM ◄─► MCP tools (in-process)
                                            │
                                            ▼
                               Kokoro / system voice (TTS) ─► Speakers

Run:
  uv run friday_voice            talk to FRIDAY through your mic
  uv run friday_voice --text     type instead of talking (voice replies still play)
  uv run friday_voice --text --mute     pure text chat
"""

import argparse
import asyncio
import logging
import sys
from datetime import datetime

from friday.brain import FridayBrain
from friday.config import config
from friday.server import build_server

EXIT_WORDS = {"exit", "quit", "goodbye", "bye", "shut down", "power down"}

CYAN, DIM, YELLOW, RESET = "\033[96m", "\033[2m", "\033[93m", "\033[0m"


def _greeting_instruction() -> str:
    hour = datetime.now().hour  # local time
    if hour >= 22 or hour < 4:
        line = "you're up late tonight. What are you up to?"
    elif hour < 12:
        line = "good morning. Early start — what are we working on?"
    elif hour < 17:
        line = "good afternoon. What do you need?"
    else:
        line = "good evening. What are you up to tonight?"
    return (
        f"[The session just started. Greet the user in one short sentence along the lines of: "
        f"'{config.USER_TITLE.capitalize()}, {line}' Don't use any tools.]"
    )


def _is_exit(text: str) -> bool:
    return text.lower().strip(" .!?") in EXIT_WORDS


async def run(text_mode: bool, mute: bool) -> None:
    print(f"{CYAN}F.R.I.D.A.Y.{RESET} {DIM}local edition — booting up{RESET}")

    # Brain + tools
    server = build_server()
    if not config.DEBUG:  # keep the console clean: no per-request HTTP logs
        logging.getLogger().setLevel(logging.WARNING)
        for noisy in ("httpx", "primp", "ddgs", "mcp", "phonemizer"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    brain = FridayBrain(config, server)
    await brain.start()
    print(f"  LLM    {config.OLLAMA_MODEL} via Ollama  ({len(brain.tools or [])} tools)")
    brain.on_tool = lambda name, args: print(f"  {DIM}» {name} {args or ''}{RESET}")

    # Voice out
    if mute:
        config.TTS_ENGINE = "none"
    from friday.voice.tts import Speaker
    speaker = Speaker(config)
    print(f"  TTS    {type(speaker.engine).__name__.replace('Engine', '')}")

    # Voice in
    mic = stt = None
    if not text_mode:
        from friday.voice.audio import Microphone
        from friday.voice.stt import WhisperSTT

        print(f"  STT    whisper {config.WHISPER_MODEL} on {config.WHISPER_DEVICE} (first run downloads it)")
        stt = WhisperSTT(config)
        mic = Microphone(config.MIC_DEVICE, config.MIC_THRESHOLD,
                         config.SILENCE_SECONDS, config.MAX_UTTERANCE_SECONDS)
        print(f"  MIC    calibrating — stay quiet for a second ...")
        threshold = await asyncio.to_thread(mic.calibrate)
        print(f"  MIC    speech threshold {threshold:.4f}")

    print(f"{DIM}  Say or type 'goodbye' to exit. Ctrl+C also works.{RESET}\n")

    def show_and_say(sentence: str) -> None:
        print(f"{CYAN}FRIDAY{RESET} {sentence}", flush=True)
        speaker.say(sentence)

    await brain.instruct(_greeting_instruction(), show_and_say)
    await asyncio.to_thread(speaker.wait)

    while True:
        # 1) Get the user's turn
        if text_mode:
            try:
                user_text = (await asyncio.to_thread(input, f"{YELLOW}You{RESET} ")).strip()
            except EOFError:
                break
        else:
            print(f"{DIM}  listening ...{RESET}", end="\r", flush=True)
            audio = await asyncio.to_thread(mic.listen)
            if audio is None:
                continue
            print(f"{DIM}  transcribing ...{RESET}", end="\r", flush=True)
            user_text = await asyncio.to_thread(stt.transcribe, audio)
            if not user_text:
                continue
            print(f"{YELLOW}You{RESET} {user_text}          ")

        if not user_text:
            continue
        if _is_exit(user_text):
            show_and_say(f"Powering down. Standing by, {config.USER_TITLE}.")
            await asyncio.to_thread(speaker.wait)
            break

        # 2) Think + speak (speech starts on the first finished sentence)
        try:
            await brain.ask(user_text, show_and_say)
        except Exception as exc:
            logging.getLogger("friday").exception("LLM error")
            show_and_say(f"Something went wrong on my end, {config.USER_TITLE}. {exc}")

        # 3) Don't listen while talking, or FRIDAY would hear herself.
        await asyncio.to_thread(speaker.wait)


def main() -> None:
    parser = argparse.ArgumentParser(description="FRIDAY — local voice assistant")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--mute", action="store_true", help="don't speak replies (text only)")
    parser.add_argument("--model", help=f"Ollama model to use (default: {config.OLLAMA_MODEL})")
    parser.add_argument("--list-mics", action="store_true", help="list audio input devices and exit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if config.DEBUG else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.list_mics:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.model:
        config.OLLAMA_MODEL = args.model

    try:
        asyncio.run(run(text_mode=args.text, mute=args.mute))
    except KeyboardInterrupt:
        print(f"\n{DIM}FRIDAY offline.{RESET}")
    except RuntimeError as exc:
        print(f"\n{YELLOW}!{RESET} {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
