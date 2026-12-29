"""Offline checks for minibench_research.py: no API keys, no network, no model calls.
The service replies below are shortened copies of real ones from December 26, 2026."""
import asyncio, os, sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test")
import httpx
import bot as b
import minibench_research as r

CLI = """
000
CDUS41 KBGM 260703
CLIBGM

CLIMATE REPORT
NATIONAL WEATHER SERVICE BINGHAMTON,NY

...THE BINGHAMTON NY CLIMATE SUMMARY FOR DECEMBER 25 2026...

TEMPERATURE (F)
 YESTERDAY
  MAXIMUM         32    114 AM  58    1964  32      0       36
SNOWFALL (IN)
  YESTERDAY        3.1          12.7  2002   0.7    2.4       T
  SNOW DEPTH       4

DEGREE DAYS
 HEATING
"""
METAR = [
    {"icaoId": "MPTO", "obsTime": 1798311600, "temp": 32, "wxString": "VCSH", "lat": 9.056, "lon": -79.391,
     "name": "Tocumen Intl, PA, PA", "rawOb": "METAR MPTO 261900Z 36016KT 9000 VCSH SCT018 32/22 Q1010"},
    {"icaoId": "MPTO", "obsTime": 1798300800, "temp": 34, "lat": 9.056, "lon": -79.391, "name": "Tocumen Intl, PA, PA", "rawOb": "x"},
    {"icaoId": "MPTO", "obsTime": 1798254000, "temp": 25, "wxString": "-RA", "lat": 9.056, "lon": -79.391, "name": "Tocumen Intl, PA, PA", "rawOb": "x"},
]
PAGE = "<html><head><style>x{}</style><script>var secret=1</script></head><body><nav>Menu</nav>" + \
    "<p>Filler paragraph about nothing.</p>" * 300 + \
    "<table><tr><td>Rio Paraguay Asuncion level</td><td>8.94 m</td></tr></table></body></html>"
seen: list[str] = []


def server(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    seen.append(url)
    assert request.headers["user-agent"] == r.USER_AGENT
    assert "authorization" not in request.headers  # no key ever leaves with these requests
    if url.endswith("/robots.txt"):
        rules = "User-agent: *\nDisallow: /" if "blocked.example" in url else "User-agent: *\nAllow: /"
        return httpx.Response(200, text=rules)
    if "aviationweather.gov" in url:
        return httpx.Response(200, json=METAR)
    if "/points/42" in url:
        return httpx.Response(200, json={"properties": {"forecast": "https://api.weather.gov/f", "timeZone": "America/New_York"}})
    if "/points/" in url:
        return httpx.Response(404, json={})  # outside the US
    if url == "https://api.weather.gov/f":
        return httpx.Response(200, json={"properties": {"periods": [
            {"name": "Tonight", "startTime": "2026-12-26T18:00:00-05:00", "detailedForecast": "Low around 26."}]}})
    if "/products/types/CLI/locations/BGM/latest" in url:
        return httpx.Response(200, json={"productText": CLI})
    if "river.example" in url:
        return httpx.Response(200, html=PAGE)
    if "scripts.example" in url:
        return httpx.Response(200, html="<html><script>app()</script></html>")
    if "inside.example" in url:
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})
    raise AssertionError(f"unexpected request {url}")


async def fake_lookup(self, host, port, **kwargs):
    import ipaddress
    try:
        ipaddress.ip_address(host)
    except ValueError:
        host = "93.184.215.14"
    return [(0, 0, 0, "", (host, port))]


def fake_web():
    client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(server), headers={"User-Agent": r.USER_AGENT})
    return patch.object(r, "make_client", client), patch.object(asyncio.BaseEventLoop, "getaddrinfo", fake_lookup)


def question(**fields):
    base = dict(question_text="What will the Rio Paraguay level at Asuncion be?", resolution_criteria="", fine_print="",
                background_info="", page_url="https://www.metaculus.com/questions/1")
    return SimpleNamespace(**{**base, **fields})


def check_plan():
    plan = r.parse_plan('Sure:\n```json\n{"queries": ["Asuncion river level today", "Paraguay river forecast December"], '
                        '"weather": {"station": "kbgm", "climate_site": "BGM", "latitude": 42.2, "longitude": -75.98}}\n```', "Q?")
    assert plan.queries == ["Asuncion river level today", "Paraguay river forecast December"]
    assert (plan.station, plan.climate_site, plan.latitude) == ("KBGM", "BGM", 42.2) and plan.wants_weather
    # nonsense from the model falls back to the old behavior and cannot shape a URL
    for bad in ("", "no json", "[1]", '{"queries": "x", "weather": 3}', '{"queries": [1, "", "a"], "weather": {"station": "../x"}}'):
        plan = r.parse_plan(bad, "Q?")
        assert plan.queries == ["Q?"] and not plan.wants_weather, (bad, plan)


def check_links():
    q = question(resolution_criteria="See [the site](https://river.example/a_(b)) and https://other.example/x\\_y.",
                 background_info="https://www.metaculus.com/questions/5 https://river.example/a_(b)")
    assert r.find_links(q) == ["https://river.example/a_(b)", "https://other.example/x_y"], r.find_links(q)


async def check_pages():
    web, dns = fake_web()
    q = question(resolution_criteria="https://river.example/level https://blocked.example/a "
                                     "https://scripts.example/b https://inside.example/c")
    with web, dns:
        seen.clear()
        text = await r.extra_research(q, r.ResearchPlan(queries=["x"]))
    assert "8.94 m" in text and "Rio Paraguay" in text and "secret" not in text and "Menu" not in text
    assert len(text) < r.PAGE_CHARS + 900, len(text)
    assert "https://blocked.example/a" not in seen  # robots.txt says no
    assert not any("169.254" in url for url in seen)  # a redirect to a private address is not followed
    public = r.hide_page_text(text)
    assert "8.94" not in public and "https://river.example/level" in public


def check_page_text():
    import json
    # a rankings file: every number keeps its model name, on one line, even when cut to size
    rows = [{"date": "2026-12-25", "model": f"org{i}/model-{i}", "usage": {"total_tokens": 1000 - i}} for i in range(200)]
    for indent in (None, 2):
        text = r.page_to_text("application/json", json.dumps({"data": rows}, indent=indent))
        assert "model: org0/model-0; usage.total_tokens: 1000" in text, text[:300]
    flat = r.page_to_text("application/json", json.dumps({"data": [{"model": f"org{i}/m", "total_tokens": i} for i in range(200)]}))
    excerpt = r.pick_excerpt(flat, "How many organizations are in the top 5 by tokens?")
    lines = [line for line in excerpt.splitlines() if line != "[...]"]
    assert len(lines) > 40 and all("model: org" in line and "total_tokens: " in line for line in lines), excerpt[:300]
    assert r.page_to_text("application/json", '{"cut off": [1, 2') == '{"cut off": [1, 2'
    # a menu that asks for JavaScript is dropped; a real page with the same notice is kept
    menu = "\n".join(["Binghamton", "Forecast", "Radar 2026", "Please turn on JavaScript to use this page."] + ["Menu item"] * 40)
    title = "Will Binghamton, NY, report at least 1 inch of snow on the ground?"
    assert r.is_empty_shell(menu, title)
    assert not r.is_empty_shell(menu + "\nBinghamton snow depth 4", title)
    assert not r.is_empty_shell(menu.replace("Please turn on JavaScript to use this page.", ""), title)


def check_encoding():
    page = '<html><head><meta http-equiv="Content-Type" content="text/html; charset=%s"></head><body>実質賃金 前年同月比 11月</body></html>'
    for named, codec in (("Shift_JIS", "cp932"), ("EUC-JP", "euc_jp"), ("utf-8", "utf-8")):
        assert "実質賃金" in r.decode_page((page % named).encode(codec), None), named
    assert "実質賃金" in r.decode_page("実質賃金".encode("cp932"), "shift_jis")  # HTTP header
    assert "實質" in r.decode_page('<meta charset="big5">實質'.encode("big5"), None)
    assert r.decode_page("é".encode(), "no-such-charset") == "é" and r.decode_page("é".encode(), None) == "é"


def check_newest_rows():
    import json
    from datetime import date, datetime, timedelta, timezone
    for text, want in (("2026-12-28", (2026, 12, 28)), ("Dec 15, 2026 | 123.14", (2026, 12, 15)), ("14-12-2026 | 6.82 mts", (2026, 12, 14)),
                       ("12/28/2026", (2026, 12, 28)), ("28/12/2026", (2026, 12, 28)), ("15. Dezember 2026", (2026, 12, 15)),
                       ("2026年12月15日", (2026, 12, 15))):
        assert r.line_date(text) == date(*want), (text, r.line_date(text))
    for text in ("no date", "version 12.5", "2026", "Mar 45, 2026", "99-99-2026"):
        assert r.line_date(text) is None, (text, r.line_date(text))
    today = datetime.now(timezone.utc).date()
    days = [today - timedelta(days=n) for n in range(400)]
    stamp = lambda day: int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())
    for order in (days, days[::-1]):  # newest first and newest last
        series = r.page_to_text("application/json", json.dumps([{"date": stamp(day), "tvl": 40000 + n} for n, day in enumerate(order)]))
        excerpt = r.pick_excerpt(series, "What will the total value locked on Stable be?")
        assert f"date: {today}; tvl:" in excerpt and f"{today - timedelta(days=20)}" in excerpt, excerpt[:200]
        assert f"{days[-1]}" not in excerpt and len(excerpt) <= r.PAGE_CHARS + 50
        table = "Menu\nDate | Open | Close\n" + "\n".join(f"{day:%b %d, %Y} | 1 | {n}" for n, day in enumerate(order))
        excerpt = r.pick_excerpt(table, "What will Nvidia close at?")
        assert "Date | Open | Close" in excerpt and f"{today:%b %d, %Y}" in excerpt, excerpt[:200]


async def check_private_addresses():
    for url in ("http://127.0.0.1/", "http://10.0.0.5/", "http://[::1]/", "ftp://a.example/", "https://a.example:8080/", "https://u:p@a.example/"):
        with fake_web()[1]:
            try:
                await r._check_public(url)
            except r.FetchError:
                continue
        raise AssertionError(f"{url} should be refused")


async def check_weather():
    web, dns = fake_web()
    with web, dns:
        us = await r.extra_research(question(), r.ResearchPlan(["x"], station="KBGM", latitude=42.2087, longitude=-75.9797))
        abroad = await r.extra_research(question(), r.ResearchPlan(["x"], station="MPTO", time_zone="America/Panama"))
    assert "SNOW DEPTH  4" in us and "Low around 26." in us and "DEGREE DAYS" not in us, us
    assert "Dec 26: high 34 C (93 F), low 32 C (90 F), 2 reports" in abroad, abroad  # local days, not UTC days
    assert "Dec 25: high 25 C" in abroad and "1 with rain" in abroad and "Climate" not in abroad


class News:
    """Stands in for asknews_sdk.AsyncAskNewsSDK."""
    calls: list = []
    fail_second = False

    def __init__(self, **kwargs): self.news = self
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False

    async def search_news(self, **kwargs):
        from datetime import datetime, timezone
        News.calls.append(kwargs)
        if News.fail_second and len(News.calls) == 2:
            raise RuntimeError("down")
        def article(url):
            return SimpleNamespace(eng_title=url, summary="s", language="en", source_id="src", article_url=url,
                                   pub_date=datetime(2026, 12, 26, tzinfo=timezone.utc))
        return SimpleNamespace(as_dicts=[article("https://n.example/same"), article(f"https://n.example/{len(News.calls)}")])


async def check_bot():
    import asknews_sdk
    web, dns = fake_web()
    q = question(resolution_criteria="https://river.example/level")
    prompts = []

    async def plan_reply(self, prompt, system_prompt=None):
        prompts.append((self.model, prompt))
        return '{"queries": ["river level today", "river outlook"], "weather": null}'

    env = {k: v for k, v in os.environ.items() if not k.startswith(("ASKNEWS", "EXA", "PERPLEXITY", "MINIBENCH"))}
    env["ASKNEWS_API_KEY"] = "k"
    with patch.dict(os.environ, env, clear=True), web, dns, \
         patch.object(asknews_sdk, "AsyncAskNewsSDK", News), patch.object(b.GeneralLlm, "invoke", plan_reply):
        bot = b.make_bot(False, "minibench")
        News.calls = []
        research = await bot.run_research(q)
        assert [c["query"] for c in News.calls] == ["river level today", "river outlook"], News.calls
        assert all(c["strategy"] == "latest news" for c in News.calls)
        assert [m for m, _ in prompts] == [b.MINIBENCH_HELPER_MODEL]  # one Haiku call, nothing else
        assert research.count("n.example/same)") == 1 and "8.94 m" in research
        assert research.index("8.94 m") < research.index("latest relevant news")
        News.calls, News.fail_second = [], True  # a failed second search keeps the first one's articles
        assert "https://n.example/1" in await bot.run_research(q)
        News.fail_second = False
        # the off switch: exactly the old behavior
        with patch.dict(os.environ, {"MINIBENCH_EXTRA_RESEARCH": "false"}):
            News.calls, prompts[:] = [], []
            seen.clear()
            old = await bot.run_research(q)
        assert [c["query"] for c in News.calls] == [q.question_text] and not prompts and not seen
        assert old.startswith("Here are the latest relevant news articles") and News.calls[0]["n_articles"] == 6


check_plan()
check_links()
check_page_text()
check_encoding()
check_newest_rows()
asyncio.run(check_pages())
asyncio.run(check_private_addresses())
asyncio.run(check_weather())
asyncio.run(check_bot())
print("MINIBENCH RESEARCH CHECKS PASSED")
