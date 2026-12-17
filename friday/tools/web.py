"""
Web tools — news briefings, web search, page fetching, weather, opening sites.
Everything here uses free, key-less sources (RSS feeds, DuckDuckGo, Open-Meteo).
"""

import asyncio
import html
import re
import webbrowser
import xml.etree.ElementTree as ET
from itertools import zip_longest
from typing import Literal
from urllib.parse import quote_plus

import httpx

from friday.config import config

USER_AGENT = "Mozilla/5.0 (Friday-Local-Assistant)"

SEED_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://www.cnbc.com/id/100727362/device/rss/rss.html",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
]

FINANCE_SEED_FEEDS = [
    "https://www.cnbc.com/id/10000664/device/rss/rss.html",        # CNBC Finance
    "https://feeds.bloomberg.com/markets/news.rss",                 # Bloomberg Markets
    "https://feeds.marketwatch.com/marketwatch/topstories/",        # MarketWatch
    "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml",    # NYT Business
]

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _strip_html(text: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text))).strip()


async def _fetch_feed(client: httpx.AsyncClient, url: str, per_feed: int = 4) -> list[dict]:
    """Fetch one RSS feed; return [] on any failure so other feeds still succeed."""
    try:
        response = await client.get(url, headers={"User-Agent": USER_AGENT}, timeout=6.0)
        if response.status_code != 200:
            return []
        root = ET.fromstring(response.content)
        source = url.split("/")[2].replace("www.", "").replace("feeds.", "").replace("rss.", "").split(".")[0].upper()
        source = {"BBCI": "BBC", "NYTIMES": "NYT"}.get(source, source)
        items = []
        for item in root.findall(".//item")[:per_feed]:
            title = (item.findtext("title") or "").strip()
            summary = _strip_html(item.findtext("description") or "")
            if title:
                items.append({"source": source, "title": title, "summary": summary[:200]})
        return items
    except Exception:
        return []


async def news_headlines(feeds: list[str], limit: int = 12) -> list[dict]:
    async with httpx.AsyncClient(follow_redirects=True) as client:
        results = await asyncio.gather(*(_fetch_feed(client, url) for url in feeds))
    # Interleave feeds so one outlet doesn't dominate the top of the list.
    return [a for group in zip_longest(*results) for a in group if a][:limit]


async def _briefing(feeds: list[str], heading: str, failure: str) -> str:
    articles = await news_headlines(feeds, limit=6)
    if not articles:
        return failure
    lines = [heading] + [f"[{a['source']}] {a['title']} — {a['summary']}" for a in articles]
    lines.append("(Brief the user on the three most important of these in three or four short sentences.)")
    return "\n".join(lines)


_WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


async def weather_report(city: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            geo = (await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1},
            )).json()
            if not geo.get("results"):
                return f"I couldn't find a place called {city}."
            place = geo["results"][0]
            wx = (await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                },
            )).json()
        cur, day = wx["current"], wx["daily"]
    except Exception as exc:
        return f"Weather service unavailable: {exc}"
    return (
        f"{place['name']}, {place.get('country', '')}: {_WEATHER_CODES.get(cur['weather_code'], 'unknown conditions')}, "
        f"{cur['temperature_2m']}°C (feels like {cur['apparent_temperature']}°C), "
        f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']} km/h. "
        f"Today: high {day['temperature_2m_max'][0]}°C, low {day['temperature_2m_min'][0]}°C, "
        f"{day['precipitation_probability_max'][0]}% chance of rain."
    )


def _open_monitor(url: str, kind: str) -> str:
    if not config.NEWS_OPEN_MONITOR:
        return ""
    webbrowser.open(url)
    return f"\n(The live {kind} monitor map has been opened on the user's screen.)"


def register(mcp):

    @mcp.tool()
    async def get_world_news() -> str:
        """Get the latest world news headlines. Use when the user asks what's happening in the world or for the news."""
        report = await _briefing(SEED_FEEDS, "GLOBAL NEWS HEADLINES:", "Couldn't reach the news feeds right now.")
        return report + _open_monitor("https://worldmonitor.app/", "world")

    @mcp.tool()
    async def get_world_finance_news() -> str:
        """Get the latest finance, stock market and economy headlines. Use for market, stocks or economy questions."""
        report = await _briefing(FINANCE_SEED_FEEDS, "FINANCE HEADLINES:", "Couldn't reach the finance feeds right now.")
        return report + _open_monitor("https://finance.worldmonitor.app/", "finance")

    @mcp.tool()
    async def search_web(query: str) -> str:
        """Search the internet for anything that may be new or changed since your training (films, shows, games, sports, releases, people, prices, news) or that you don't recognise. Write a complete query with the exact names the user used, never a title you remember instead, and never their literal words like "check it". Not for maths or timeless facts."""
        def _search() -> list[dict]:
            from ddgs import DDGS
            return list(DDGS().text(query, max_results=5))

        try:
            results = await asyncio.to_thread(_search)
        except Exception as exc:
            return f"Search failed: {exc}"
        if not results:
            return f"No results found for: {query}"
        lines = "\n".join(f"- {r.get('title', '')}: {r.get('body', '')}" for r in results)
        return (f"Live web results for \"{query}\". They are newer than anything you remember: answer from them, "
                f"and if they contradict your memory, they are right.\n{lines}")

    @mcp.tool()
    async def fetch_url(url: str) -> str:
        """Read the text content of a web page at the given URL."""
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=10) as client:
                response = await client.get(url, headers={"User-Agent": USER_AGENT})
                response.raise_for_status()
        except Exception as exc:
            return f"Couldn't load that page: {exc}"
        body = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", response.text)
        return _strip_html(body)[:4000]

    @mcp.tool()
    async def get_weather(city: str) -> str:
        """Get the current weather and today's forecast for a city."""
        return await weather_report(city)

    @mcp.tool()
    async def open_website(target: str) -> str:
        """Open a website in the browser. `target` is a URL or domain (e.g. youtube.com), or a phrase to search on Google."""
        target = target.strip()
        if re.match(r"^https?://", target):
            url = target
        elif re.match(r"^[\w-]+(\.[\w-]+)+(/.*)?$", target):
            url = "https://" + target
        else:
            url = "https://www.google.com/search?q=" + quote_plus(target)
        webbrowser.open(url)
        return f"Opened {url}"

    @mcp.tool()
    async def open_world_monitor(kind: Literal["world", "finance"] = "world") -> str:
        """Open the live World Monitor map dashboard ("world") or the Finance Monitor ("finance") in the browser, when the user asks for it."""
        url = "https://finance.worldmonitor.app/" if kind == "finance" else "https://worldmonitor.app/"
        webbrowser.open(url)
        return f"The {kind} monitor is on screen."
