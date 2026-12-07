"""WebScraper -- buffer-native web fetching, rendering, and scraping."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Any

from peteos.oap.agentic_object import AgenticObject

from petekit.log.logohr import Logohr
from petekit.text.buffer_manager import Buffer, HookPoint
from petekit.utils.text_formatters import format_dict_list_for_buffer
from petekit.utils.web_utils import (
    _fetch_html,
    _format_for_buffer,
    _parse_soup,
    _render_chrome,
)

_logger = logging.getLogger("web_scraper")

_WEB_OPTION_SUFFIX = "[web]"
_WEB_STATUS_SUFFIX = ":status"
_WEB_OPTION_PATTERN = r".*\[web\]$"
_WEB_SCRAPER_DOC_BUFFER = "doc/web_scraper"
_WEB_SCRAPER_LOG_CHANNEL = "web_scraper"
_WEB_DEFAULT_TIMEOUT = 15
_WEB_MODES = ("raw", "render", "scrape")

_WEB_SCRAPER_DOC = """\
## WebScraper

You can fetch web pages into buffers and extract structured data from
them. Everything is driven by buffers: you create an origin buffer, attach
an option buffer that declares the request, and the origin holds the
result while a status buffer tells you how the request went.

### How to run a web request

The buffer names in this example are placeholders -- pick any name you
like. The example fetches a page into a buffer named `my_project/my_page`:

1. Create the origin buffer `my_project/my_page` (start it empty). The
   name is arbitrary -- `my_project/my_page` is only an example, not a
   required name.
2. Create the option buffer `my_project/my_page[web]` with the request
   declaration:

```json
{
  "url": "https://example.com",
  "mode": "raw",
  "selector": "a[href]",
  "attr": ["href"],
  "sync": true,
  "timeout": 15
}
```

- `url` -- required; must start with http:// or https://.
- `mode` -- what the origin should hold when the request is done:
  `raw` fetches the page via HTTP, `render` fetches it through headless
  Chrome (for pages that need JavaScript), and `scrape` fetches via HTTP
  and extracts the elements matching `selector` into structured records.
  Default: `raw`.
- `selector` -- CSS selector; required for `scrape` mode. `attr`
  optionally names one attribute or a list of attributes to extract from
  each match (otherwise the element text is returned).
- `sync` -- default `true`. When true, the option write blocks until the
  request is done and the origin is filled. When false, the write returns
  immediately and `my_project/my_page:status` tells you when the request
  finished.
- `timeout` -- request timeout in seconds. Default: 15.

Rewriting the option buffer re-runs the request with the new declaration.

### The status buffer

`my_project/my_page:status` holds the request metadata as JSON: `status` is one of
`running`, `done`, or `error`; `error` carries the failure reason
(timeout, HTTP error code, invalid selector); `finished_at` is set once
the request completed. Read it to reason about freshness and failures --
the origin itself only ever holds the result.

### Cleanup

Dropping the option buffer deregisters the machinery and drops
`my_project/my_page:status`. Dropping the origin drops the option buffer with it.

WebScraper logs diagnostics to the log channel `log/web_scraper` -- errors,
warnings, and lifecycle events. The channel's behavior (severity threshold,
agent alerts, terminal mirror) is configured on `log/web_scraper[log]`;
see `doc/logohr`.
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


def _origin_name_from_option(option_name: str) -> str:
    # Derive the origin buffer name from an option buffer name.
    return option_name.removesuffix(_WEB_OPTION_SUFFIX)


def _status_payload(config: dict[str, Any], status: str, error: str | None = None) -> dict[str, Any]:
    """Build the status snapshot for one request state.

    `finished_at` only appears once the request completed -- a running
    request has no completion time yet.
    """
    # Assemble the snapshot -- error and finished_at are always present for
    # a stable shape: an agent can read any key in any state.
    payload: dict[str, Any] = {
        "status": status,
        "url": config["url"],
        "mode": config["mode"],
        "error": error,
        "finished_at": None,
    }

    # Stamp the completion time on terminal states only.
    if status != "running":
        payload["finished_at"] = datetime.now().isoformat(timespec="seconds")
    return payload


def _read_option_config(buffer: Buffer) -> dict[str, Any] | str:
    """Parse the option buffer's config and fill the defaults.

    Returns the config dict on success -- `url`, `mode`, `selector`, `attr`,
    `sync`, and `timeout` are always present. Returns an error string when
    the declaration is malformed.
    """
    # Parse: the declaration must be a JSON object.
    text = buffer.get_text() or ""
    try:
        config = json.loads(text)
    except json.JSONDecodeError as e:
        return f"option buffer '{buffer.name}' is not valid JSON: {e}"
    if not isinstance(config, dict):
        return f"option buffer '{buffer.name}' must be a JSON object"

    # URL: required and must be a web URL.
    url = config.get("url")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return f"option buffer '{buffer.name}' needs a 'url' starting with http:// or https://"

    # Mode: one of the known request kinds.
    mode = config.get("mode", "raw")
    if mode not in _WEB_MODES:
        return (
            f"option buffer '{buffer.name}' has an unknown mode '{mode}' "
            f"(expected one of: {', '.join(_WEB_MODES)})"
        )

    # Selector: required for scrape mode -- it names what to extract.
    selector = config.get("selector")
    if mode == "scrape" and (not isinstance(selector, str) or not selector.strip()):
        return f"option buffer '{buffer.name}' needs a 'selector' for scrape mode"

    # Sync: an optional toggle -- a wrong type would silently change the mode.
    sync = config.get("sync", True)
    if not isinstance(sync, bool):
        return f"option buffer '{buffer.name}' must declare 'sync' as a boolean"

    # Timeout: an optional positive integer in seconds.
    timeout = config.get("timeout", _WEB_DEFAULT_TIMEOUT)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        return f"option buffer '{buffer.name}' must declare 'timeout' as a positive integer (seconds)"

    # Fill the defaults so the runner can rely on every key being present.
    config.setdefault("mode", mode)
    config.setdefault("selector", selector)
    config.setdefault("attr", None)
    config.setdefault("sync", sync)
    config.setdefault("timeout", timeout)
    return config


async def _write_status(ws: "WebScraper", origin_name: str, payload: dict[str, Any]) -> None:
    """Overwrite the origin's status buffer with the given snapshot."""
    # Overwrite the status buffer -- it holds the current request snapshot.
    status_buffer = f"{origin_name}{_WEB_STATUS_SUFFIX}"
    result = await ws.create_buffer(status_buffer, text=json.dumps(payload, indent=2), overwrite=True)
    if not result.get("ok"):
        _logger.error(f"[_write_status] failed to write '{status_buffer}': {result.get('error')}")


async def _perform_scrape(config: dict[str, Any]) -> dict[str, Any]:
    """Run the request declared by the config.

    Returns {{"ok": True, "text": ...}} on success -- `text` is the content
    the origin buffer should hold and `diagnostics` carries one message per
    parser warning for the agent's log stream. Returns
    {{"ok": False, "error": ...}} on failure.
    """
    # Dispatch: render goes through headless Chrome, the rest via HTTP.
    mode = config["mode"]
    url = config["url"]
    timeout = config["timeout"]
    if mode == "render":
        html = await asyncio.to_thread(_render_chrome, url, timeout=timeout)
    else:
        html = await asyncio.to_thread(_fetch_html, url, timeout=timeout)
    if html.startswith("Error"):
        return {"ok": False, "error": html}

    # Scrape mode extracts structured records from the fetched page.
    if mode == "scrape":
        soup, diagnostics = _parse_soup(html)
        try:
            elements = soup.select(config["selector"])
        except Exception:
            return {"ok": False, "error": f"invalid CSS selector '{config['selector']}'"}

        # Build one record per matched element, per the attr declaration.
        records = []
        attr = config.get("attr")
        for element in elements:
            if attr is None:
                records.append({"text": element.get_text(strip=True)})
            elif isinstance(attr, list):
                records.append({a: element.get(a, "") for a in attr})
            else:
                records.append({attr: element.get(attr, "")})
        return {"ok": True, "text": format_dict_list_for_buffer(records), "diagnostics": diagnostics}

    # Raw and render hold the formatted page.
    text, diagnostics = _format_for_buffer(html)
    return {"ok": True, "text": text, "diagnostics": diagnostics}


async def _run_scrape(ws: "WebScraper", origin_name: str, config: dict[str, Any]) -> None:
    """Perform the request and publish origin and status.

    Guarded writes: the option or origin may be dropped while an async
    fetch is in flight -- in that case the results are discarded.
    """
    # Guard: the origin is already gone -- nothing to publish.
    if ws.get_buffer(origin_name) is None:
        return
    result = await _perform_scrape(config)

    # Guard: the option is the single source of truth -- if it was dropped
    # while the request ran, the machinery is deregistered and the results
    # are discarded. Same for a dropped origin: a publish cannot resurrect it.
    option_buffer = f"{origin_name}{_WEB_OPTION_SUFFIX}"
    if ws.get_buffer(option_buffer) is None or ws.get_buffer(origin_name) is None:
        return

    # Route parser diagnostics to the agent's log stream -- a caught warning
    # means the parse degraded and the published content may not match the
    # declaration. Emitted at error severity: the default channel threshold
    # drops anything below it, and the agent must see the parse degraded.
    for message in result.get("diagnostics", []):
        await ws.log(_WEB_SCRAPER_LOG_CHANNEL, "error", message)

    # Publish: the origin holds the result, the status records the outcome.
    if result["ok"]:
        await ws.create_buffer(origin_name, text=result["text"], overwrite=True)
        await _write_status(ws, origin_name, _status_payload(config, "done"))
    else:
        await _write_status(ws, origin_name, _status_payload(config, "error", error=result["error"]))


# -------------------------------------------------------------------------------------------------------------------- #
# Hooks                                                                                                                #
# -------------------------------------------------------------------------------------------------------------------- #


async def _before_update_web_option(
    ws: "WebScraper",
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Validate the option config before the write is committed.

    Returns an error string to reject the write, None to allow it.
    """
    # Validate: the config must be a well-formed request declaration.
    result = _read_option_config(new_buffer)
    if isinstance(result, str):
        return result
    return None


async def _after_update_web_option(
    ws: "WebScraper",
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Run the request declared by the option config.

    Sync mode awaits the fetch inside this hook -- the writing agent blocks
    until the origin is filled. Async mode dispatches a background task and
    returns immediately; the status buffer is the completion signal.
    """
    # Parse the validated config; the BEFORE hook already checked it.
    config = _read_option_config(new_buffer)
    if isinstance(config, str):
        _logger.error(f"[_after_update_web_option] skipped an invalid option: {config}")
        return
    origin_name = _origin_name_from_option(new_buffer.name)

    # Mark the request as running, then fetch -- sync mode blocks this hook.
    await _write_status(ws, origin_name, _status_payload(config, "running"))
    if config["sync"]:
        await _run_scrape(ws, origin_name, config)
        return

    # Async: dispatch the fetch as a tracked background task.
    task = asyncio.create_task(_run_scrape(ws, origin_name, config))
    ws._web_tasks.add(task)
    task.add_done_callback(ws._web_tasks.discard)


async def _after_drop_web_option(
    ws: "WebScraper",
    buffer: Buffer,
    args: dict[str, Any],
) -> None:
    """Tear the machinery down -- the status buffer goes with the option."""
    # The status buffer only exists when a request ran; drop it if present.
    origin_name = _origin_name_from_option(buffer.name)
    status_buffer = f"{origin_name}{_WEB_STATUS_SUFFIX}"
    if ws.get_buffer(status_buffer) is not None:
        drop_result = await ws.drop_buffer(status_buffer)
        if not drop_result.get("ok"):
            _logger.error(f"[_after_drop_web_option] failed to drop '{status_buffer}': {drop_result.get('error')}")


# -------------------------------------------------------------------------------------------------------------------- #
# WebScraper                                                                                                           #
# -------------------------------------------------------------------------------------------------------------------- #


class WebScraper(Logohr, AgenticObject):
    """I fetch web pages into buffers and extract structured data from them.
    `doc/web_scraper` holds details."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Keep references to in-flight async fetches so they are not garbage
        # collected while running.
        self._web_tasks: set[asyncio.Task] = set()

        # Seed the doc buffer with the module documentation.
        self._create_buffer(_WEB_SCRAPER_DOC_BUFFER, text=_WEB_SCRAPER_DOC)

        # Hooks on the [web] option pattern: the option buffer is the single
        # source of truth -- its lifecycle registers and deregisters everything.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "web_scraper_validate_option",
            _WEB_OPTION_PATTERN,
            lambda ws, buf, args: _before_update_web_option(ws, None, buf, args),
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "web_scraper_validate_option",
            _WEB_OPTION_PATTERN,
            _before_update_web_option,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "web_scraper_run_option",
            _WEB_OPTION_PATTERN,
            lambda ws, buf, args: _after_update_web_option(ws, None, buf, args),
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "web_scraper_run_option",
            _WEB_OPTION_PATTERN,
            _after_update_web_option,
            apply_to_existing=True,
        )
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "web_scraper_cleanup_option",
            _WEB_OPTION_PATTERN,
            _after_drop_web_option,
            apply_to_existing=True,
        )
