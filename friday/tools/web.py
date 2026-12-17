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
from urllib.parse import quote_plus

import httpx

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


async def _briefing(feeds: list[str], heading: str, failure: str) -> str:
    async with httpx.AsyncClient(follow_redirects=True) as client:
        results = await asyncio.gather(*(_fetch_feed(client, url) for url in feeds))
    # Interleave feeds so one outlet doesn't dominate the top of the list.
    articles = [a for group in zip_longest(*results) for a in group if a]
    if not articles:
        return failure
    lines = [heading]
    for a in articles[:12]:
        lines.append(f"[{a['source']}] {a['title']} — {a['summary']}")
    return "\n".join(lines)


def register(mcp):

    @mcp.tool()
    async def get_world_news() -> str:
        """Get the latest world news headlines. Use when the user asks what's happening in the world, for news, or to be briefed."""
        return await _briefing(SEED_FEEDS, "GLOBAL NEWS HEADLINES:", "The news feeds are unresponsive right now.")

    @mcp.tool()
    async def get_world_finance_news() -> str:
        """Get the latest finance, stock market and economy headlines. Use for market, stocks or economy questions."""
        return await _briefing(FINANCE_SEED_FEEDS, "FINANCE HEADLINES:", "The finance feeds are unresponsive right now.")

    @mcp.tool()
    async def search_web(query: str) -> str:
        """Search the internet for current facts, people, events or anything you don't know. Returns top result snippets."""
        def _search() -> list[dict]:
            from ddgs import DDGS
            return list(DDGS().text(query, max_results=5))

        try:
            results = await asyncio.to_thread(_search)
        except Exception as exc:
            return f"Search failed: {exc}"
        if not results:
            return f"No results found for: {query}"
        return "\n".join(f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})" for r in results)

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
        except Exception as exc:
            return f"Weather service unavailable: {exc}"
        cur, day = wx["current"], wx["daily"]
        return (
            f"{place['name']}, {place.get('country', '')}: {_WEATHER_CODES.get(cur['weather_code'], 'unknown conditions')}, "
            f"{cur['temperature_2m']}°C (feels like {cur['apparent_temperature']}°C), "
            f"humidity {cur['relative_humidity_2m']}%, wind {cur['wind_speed_10m']} km/h. "
            f"Today: high {day['temperature_2m_max'][0]}°C, low {day['temperature_2m_min'][0]}°C, "
            f"{day['precipitation_probability_max'][0]}% chance of rain."
        )

    @mcp.tool()
    async def open_website(target: str) -> str:
        """Open a website in the user's browser. `target` is a URL or domain (e.g. youtube.com), or a search phrase to Google."""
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
    async def open_world_monitor() -> str:
        """Open the live World Monitor map dashboard in the browser. Use after a world news brief."""
        webbrowser.open("https://worldmonitor.app/")
        return "World Monitor is on screen."

    @mcp.tool()
    async def open_finance_world_monitor() -> str:
        """Open the live Finance Monitor dashboard in the browser. Use after a finance news brief."""
        webbrowser.open("https://finance.worldmonitor.app/")
        return "Finance Monitor is on screen."


_WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "light showers", 81: "showers", 82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}
