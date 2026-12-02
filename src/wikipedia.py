"""Read a film's "Starring" list (in billing order) and plot summary from its
English Wikipedia article, caching the raw API responses on disk."""

import json
import re
from pathlib import Path
from urllib.parse import quote, unquote

import httpx

API_URL = "https://en.wikipedia.org/w/api.php"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "wikipedia"
PLOT_CACHE_DIR = CACHE_DIR / "plots"
USER_AGENT = "movie-matcher/0.1 (https://github.com/Jlod95; portfolio project) httpx"
TIMEOUT = httpx.Timeout(10.0, read=60.0)

# Section names tried in order for the plot; the lead section is the fallback.
PLOT_SECTIONS = ("plot", "synopsis", "premise")
HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$", flags=re.MULTILINE)

# Templates whose parameters are list items, e.g. {{ubl|A|B}} or {{plainlist|* A}}.
LIST_TEMPLATES = {
    "plainlist",
    "plain list",
    "ubl",
    "unbulleted list",
    "bulleted list",
    "flatlist",
    "hlist",
}
# Templates that just wrap their first parameter, e.g. {{nowrap|Tom Hanks}}.
WRAPPER_TEMPLATES = {"nowrap", "nobr", "no wrap"}


class WikipediaError(RuntimeError):
    """Raised when the Wikipedia API returns something unexpected."""


def title_from_url(url: str) -> str:
    """'https://en.wikipedia.org/wiki/Forrest_Gump' -> 'Forrest Gump'"""
    return unquote(url.rsplit("/wiki/", 1)[1]).replace("_", " ")


def fetch_starring(wikipedia_title: str) -> list[str]:
    """Return the infobox "starring" names for a film, in order ([] if none).

    Reads data/raw/wikipedia/{title}.json if it exists; otherwise fetches the
    lead section's wikitext and saves the raw response there first.
    """
    cache_file = CACHE_DIR / f"{quote(wikipedia_title, safe='')}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        raw = _fetch_lead_wikitext(wikipedia_title)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
    return parse_starring(raw["parse"]["wikitext"])


def fetch_plot(wikipedia_title: str) -> str:
    """Return the plain text of the film's Plot section ("" if none found).

    Falls back to a Synopsis or Premise section, then to the lead section.
    Reads data/raw/wikipedia/plots/{title}.json if it exists; otherwise fetches
    the article as plain text (Wikipedia's TextExtracts) and saves it there first.
    """
    cache_file = PLOT_CACHE_DIR / f"{quote(wikipedia_title, safe='')}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        raw = _api_get(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "wiki",
                "titles": wikipedia_title,
            },
            wikipedia_title,
        )
        page = raw["query"]["pages"][0]
        if page.get("missing") or page.get("invalid"):
            raise WikipediaError(f"No Wikipedia page called {wikipedia_title!r}")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
    return extract_plot(raw["query"]["pages"][0].get("extract", ""))


def extract_plot(text: str) -> str:
    """Pick the plot section out of a plain-text article with "== Heading ==" lines."""
    # sections[0] is the lead; then (level, heading, body) for each heading.
    parts = HEADING.split(text)
    lead = parts[0]
    sections = [
        (len(parts[i]), parts[i + 1].casefold(), parts[i + 2])
        for i in range(1, len(parts), 3)
    ]

    for wanted in PLOT_SECTIONS:
        for i, (level, heading, body) in enumerate(sections):
            if level == 2 and heading.startswith(wanted):
                # Include subsections (=== Part one === etc.) up to the next "==".
                bodies = [body]
                for sub_level, _, sub_body in sections[i + 1 :]:
                    if sub_level <= 2:
                        break
                    bodies.append(sub_body)
                return _clean("\n".join(bodies))
    return _clean(lead)


def _clean(text: str) -> str:
    paragraphs = [" ".join(line.split()) for line in text.split("\n")]
    return "\n".join(p for p in paragraphs if p)


def _fetch_lead_wikitext(title: str) -> dict:
    return _api_get(
        {"action": "parse", "page": title, "prop": "wikitext", "section": 0}, title
    )


def _api_get(params: dict, title: str) -> dict:
    response = httpx.get(
        API_URL,
        params={**params, "redirects": 1, "format": "json", "formatversion": 2},
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise WikipediaError(
            f"Wikipedia API returned {response.status_code} for {title!r}: "
            f"{response.text[:200]}"
        )
    data = response.json()
    if "error" in data:  # e.g. missing page: the API still answers 200
        raise WikipediaError(f"Wikipedia API error for {title!r}: {data['error']}")
    return data


def parse_starring(wikitext: str) -> list[str]:
    """Extract the ordered "starring" names from an {{Infobox film}}."""
    value = _infobox_field(wikitext, "starring")
    if not value:
        return []

    text = re.sub(r"<!--.*?-->", "", value, flags=re.DOTALL)
    text = re.sub(r"<ref[^>/]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    # [[Target|Shown]] -> Shown, [[Target]] -> Target
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = _expand_templates(text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("'''", "").replace("''", "")

    names = []
    for line in text.split("\n"):
        name = line.strip().lstrip("*#").strip()
        if name:
            names.append(name)
    return names


def _expand_templates(text: str) -> str:
    """Replace innermost {{...}} repeatedly: list templates become one item per
    line, wrappers become their content, anything else (footnotes etc.) is dropped.
    """
    innermost = re.compile(r"\{\{([^{}]*)\}\}")

    def replace(match: re.Match) -> str:
        name, *params = match.group(1).split("|")
        name = name.strip().lower()
        params = [p for p in params if "=" not in p]  # drop class=, style= etc.
        if name in LIST_TEMPLATES:
            return "\n" + "\n".join(params) + "\n"
        if name in WRAPPER_TEMPLATES and params:
            return params[0]
        return ""

    while True:
        new = innermost.sub(replace, text)
        if new == text:
            return text
        text = new


def _infobox_field(wikitext: str, field: str) -> str | None:
    """Return the raw value of `field` in the first {{Infobox film ...}}."""
    start = re.search(r"\{\{\s*Infobox film", wikitext, flags=re.IGNORECASE)
    if not start:
        return None

    # Walk the infobox, splitting on "|" only outside nested {{ }} and [[ ]].
    params, current, depth = [], [], 0
    i = start.end()
    while i < len(wikitext):
        pair = wikitext[i : i + 2]
        if pair in ("{{", "[["):
            depth += 1
            current.append(pair)
            i += 2
            continue
        if pair in ("}}", "]]"):
            if depth == 0 and pair == "}}":
                break  # end of the infobox
            depth -= 1
            current.append(pair)
            i += 2
            continue
        if wikitext[i] == "|" and depth == 0:
            params.append("".join(current))
            current = []
        else:
            current.append(wikitext[i])
        i += 1
    params.append("".join(current))

    for param in params:
        key, sep, value = param.partition("=")
        if sep and key.strip().lower() == field:
            return value.strip()
    return None
