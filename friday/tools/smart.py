"""
Smarter abilities — screen vision, chat with your documents, morning briefing.
"""

import asyncio
import io
from datetime import datetime

import ollama

from friday import reminders
from friday.config import config
from friday.documents import DocumentIndex
from friday.tools import web
from friday.tools.pc import screenshot_image
from friday.tools.productivity import open_todos
from friday.tools.system import current_time, system_status

_docs: DocumentIndex | None = None


def _model_installed(names: set[str], model: str) -> bool:
    return model in names or f"{model}:latest" in names


async def describe_screen(question: str) -> str:
    client = ollama.AsyncClient(host=config.OLLAMA_HOST)
    names = {m.model for m in (await client.list()).models}
    if not _model_installed(names, config.VISION_MODEL):
        return (f"My vision model ({config.VISION_MODEL}) isn't installed. "
                f"Tell the user to run: ollama pull {config.VISION_MODEL}")

    def _capture() -> bytes:
        image = screenshot_image().convert("RGB")
        image.thumbnail((1600, 1600))  # plenty of detail, much faster to process
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    png = await asyncio.to_thread(_capture)
    response = await client.chat(
        model=config.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": f"This is a screenshot of the user's computer screen. {question}\n"
                       "Answer in two or three plain sentences, no lists or markdown. Name the main app or window "
                       "and what it shows. If there is an error message, quote it exactly.",
            "images": [png],
        }],
        keep_alive="2m",  # free the VRAM soon after; the main model needs it
        options={"temperature": 0.2},
    )
    from friday.brain import _record_usage
    _record_usage(config.VISION_MODEL, response, chat=False)
    return response.message.content.strip() or "I couldn't make out anything on the screen."


def register(mcp):

    @mcp.tool()
    async def look_at_screen(question: str = "Describe what is on the screen.") -> str:
        """Look at the user's screen and answer a question about it: what's open, read an error message, explain a chart or code."""
        try:
            return await describe_screen(question)
        except Exception as exc:
            return f"Screen vision failed: {exc}"

    @mcp.tool()
    async def search_my_documents(question: str) -> str:
        """Search the user's own documents (PDFs, Word files, notes in their FRIDAY documents folder) and return relevant passages."""
        global _docs
        try:
            _docs = _docs or DocumentIndex()
            stats = await asyncio.to_thread(_docs.refresh)
            if stats["files"] == 0:
                return (f"The documents folder is empty. Ask the user to put PDFs, Word or text files in: {config.DOCS_DIR}")
            hits = await asyncio.to_thread(_docs.search, question, 4)
        except Exception as exc:
            return f"Document search failed: {exc}"
        if not hits:
            return "I couldn't read any text from the documents in the folder."
        return "\n\n".join(f"[{h['file']}] {h['text']}" for h in hits)

    @mcp.tool()
    async def morning_briefing() -> str:
        """Full daily briefing: time, local weather, top news, today's reminders, open to-dos and system status. Use for 'good morning', 'brief me on my day', 'daily briefing'."""
        weather_task = (web.weather_report(config.HOME_CITY) if config.HOME_CITY
                        else asyncio.sleep(0, result="No home city set (HOME_CITY in .env), so no weather."))
        weather, news, status = await asyncio.gather(
            weather_task, web.news_headlines(web.SEED_FEEDS, limit=5), asyncio.to_thread(system_status))

        today = datetime.now().date()
        todays = [r for r in reminders.pending() if datetime.fromtimestamp(r["due"]).date() == today]
        todos = open_todos()

        sections = [
            f"TIME: {current_time()}",
            f"WEATHER: {weather}",
            "TOP NEWS:\n" + ("\n".join(f"- {a['title']}" for a in news) or "- news feeds unavailable"),
            "TODAY'S REMINDERS:\n" + ("\n".join(f"- {reminders.describe(r)}" for r in todays) or "- none"),
            "OPEN TO-DOS:\n" + ("\n".join(f"- {t['text']}" for t in todos[:6]) or "- none"),
            f"SYSTEM:\n{status}",
            "Deliver this as a brisk spoken briefing of about six sentences: weather first, then the two or three "
            "biggest headlines, then reminders and to-dos. Mention system health only if something looks wrong.",
        ]
        return "\n\n".join(sections)
