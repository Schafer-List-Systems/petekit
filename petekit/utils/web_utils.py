"""WebUtils - shared helpers for web scraping and rendering."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from petekit.utils.text_formatters import format_dict_list_for_buffer


def _find_chrome() -> str:
    for binary in ("google-chrome", "chromium-browser", "chromium"):
        try:
            result = subprocess.run(
                ("which", binary),
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().split()[0]
        except Exception:
            continue
    return "google-chrome"


_CHROME_BIN = _find_chrome()


class _ChromeRenderError(Exception):
    """Chrome rendering failed -- the message is the agent-facing error detail."""


def _translate_network_error(error_text: str, url: str) -> str:
    """Translate a Chrome network error into the agent-facing outcome.

    Auth failures name the wall: the agent must learn that the server demanded
    credentials rather than see a cryptic net:: error or a bare timeout.
    """
    # Credential errors are the auth wall -- the challenge stalled and Chrome
    # cancelled the request without a status code ever reaching the client.
    if "AUTH" in error_text.upper() or "CREDENTIAL" in error_text.upper():
        return (
            f"HTTP 401 Unauthorized for {url} -- the server demands authentication "
            f"(network error {error_text}). The page is behind an authentication wall "
            f"and cannot be rendered without credentials."
        )
    return f"navigation failed: {error_text}"


def _fetch_html(url: str, timeout: int = 15) -> str:
    """Fetch raw HTML from a URL using httpx."""
    import httpx
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36"
            },
        ) as client:
            response = client.get(url)
            response.raise_for_status()
            return response.text
    except Exception as e:
        return f"Error fetching URL: {type(e).__name__}: {e}"


def _render_chrome(url: str, timeout: int = 30) -> str:
    """Render a URL via headless Chrome and return the DOM output.

    Drives Chrome over the DevTools Protocol so the HTTP status of the very
    navigation rendered is read from Chrome's own network stack -- a 401 or
    403 from the target server is reported as an error instead of being
    stored as page content. Returns the DOM on success, or an error string
    starting with "Error".
    """
    # Launch Chrome with a throwaway profile -- the DevTools endpoint file
    # appears inside it once the debugging server accepts connections.
    user_data_dir = tempfile.mkdtemp(prefix="web_render_")
    try:
        proc = subprocess.Popen(
            (
                _CHROME_BIN,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--remote-debugging-port=0",
                f"--user-data-dir={user_data_dir}",
                "about:blank",
            ),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        shutil.rmtree(user_data_dir, ignore_errors=True)
        return f"Error rendering page: {type(e).__name__}: {e}"

    # Drive the navigation over CDP -- the deadline covers every phase.
    deadline = time.monotonic() + timeout
    try:
        ws_url = _await_devtools_endpoint(proc, user_data_dir, deadline)
        return _render_chrome_via_cdp(ws_url, url, deadline)
    except _ChromeRenderError as e:
        return f"Error: {e}"
    except TimeoutError:
        return f"Error: Page render timed out after {timeout} seconds."
    except Exception as e:
        return f"Error rendering page: {type(e).__name__}: {e}"
    finally:
        # Terminate Chrome and remove the throwaway profile.
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(user_data_dir, ignore_errors=True)


def _await_devtools_endpoint(proc: subprocess.Popen, user_data_dir: str, deadline: float) -> str:
    """Wait for Chrome's DevTools websocket endpoint and return its URL.

    Chrome writes the port and the browser websocket path into
    DevToolsActivePort inside the profile directory once the debugging
    server accepts connections. Raises _ChromeRenderError when Chrome exits
    early or the deadline passes before the file appears.
    """
    port_file = Path(user_data_dir) / "DevToolsActivePort"
    while True:
        # Chrome exiting early -- there is nothing to connect to.
        if proc.poll() is not None:
            raise _ChromeRenderError(f"Chrome exited with code {proc.returncode}.")

        # The endpoint file holds the port (line 1) and the ws path (line 2).
        if port_file.exists():
            lines = port_file.read_text().splitlines()
            if len(lines) >= 2 and lines[0].strip() and lines[1].strip():
                return f"ws://127.0.0.1:{lines[0].strip()}{lines[1].strip()}"

        if time.monotonic() >= deadline:
            raise _ChromeRenderError("Page render timed out.")
        time.sleep(0.05)


def _render_chrome_via_cdp(ws_url: str, url: str, deadline: float) -> str:
    """Connect to Chrome's DevTools socket and render the URL over CDP.

    Raises _ChromeRenderError on connection failures, HTTP errors, network
    failures, or an exhausted deadline.
    """
    # The sync client keeps this helper a plain blocking call -- the calling
    # tools are async, but _render_chrome's contract is sync.
    from websockets.sync.client import connect

    try:
        with connect(ws_url, open_timeout=max(1.0, deadline - time.monotonic()), close_timeout=2) as connection:
            return _navigate_and_collect(connection, url, deadline)
    except TimeoutError:
        raise _ChromeRenderError("Page render timed out.")


def _navigate_and_collect(connection: Any, url: str, deadline: float) -> str:
    """Attach to the page target, navigate once, and return the DOM.

    The main-frame HTTP status comes from Chrome's own network events -- the
    truth of the navigation rendered, with no second request from a second
    client. Raises _ChromeRenderError on HTTP errors, network failures, or
    an exhausted deadline.
    """
    # Command counter: every request carries a unique id for response pairing.
    next_id = 1
    session_id: str | None = None
    buffered: list[dict[str, Any]] = []

    # Status of the main-frame document response, load completion, and the
    # main navigation's network failure -- None until the events arrive.
    status: tuple[int, str] | None = None
    failure: str | None = None
    loaded = False

    def request(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a CDP command and return its result, buffering events in transit."""
        nonlocal next_id
        message: dict[str, Any] = {"id": next_id, "method": method, "params": params or {}}
        if session_id is not None:
            message["sessionId"] = session_id
        connection.send(json.dumps(message))
        command_id = next_id
        next_id += 1

        # Skip events until the matching response arrives -- they are processed
        # by the navigation pump below.
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _ChromeRenderError("Page render timed out.")
            received = json.loads(connection.recv(timeout=remaining))
            if received.get("id") == command_id:
                if "error" in received:
                    detail = received["error"].get("message", "unknown error")
                    raise _ChromeRenderError(f"{method} failed: {detail}")
                return received.get("result", {})
            buffered.append(received)

    def process_event(message: dict[str, Any]) -> None:
        """Extract the main-frame status and load completion from CDP events."""
        nonlocal status, failure, loaded
        method = message.get("method")
        params = message.get("params", {})

        # The main frame's document response carries the HTTP status --
        # subresources and child frames are not the navigation.
        if method == "Network.responseReceived":
            frame = params.get("frame", {})
            if params.get("type") == "Document" and not frame.get("parentId") and status is None:
                response = params.get("response", {})
                status = (response.get("status", 0), response.get("statusText", ""))

        # The main document failing precedes any document response --
        # subresource failures after it are not the navigation.
        elif method == "Network.loadingFailed":
            if status is None and failure is None:
                failure = params.get("errorText", "request failed")

        # An auth challenge stalls the navigation -- headless Chrome has no
        # dialog to answer it, so the request waits forever. The challenge IS
        # the server's rejection: report it instead of timing out.
        elif method == "Network.authRequired":
            challenge = params.get("authChallenge") or {}
            scheme = challenge.get("scheme", "unknown")
            raise _ChromeRenderError(
                f"HTTP 401 Unauthorized for {url} -- the server demands authentication "
                f"(scheme '{scheme}'). The page is behind an authentication wall and "
                f"cannot be rendered without credentials."
            )

        # The load event only counts once the document response named a status.
        elif method == "Page.loadEventFired":
            if status is not None:
                loaded = True

    # Attach to the initial about:blank page target -- the session scopes
    # every subsequent command and event.
    targets = request("Target.getTargets")
    pages = [t for t in targets.get("targetInfos", []) if t.get("type") == "page"]
    if not pages:
        raise _ChromeRenderError("no page target found in Chrome.")
    attached = request("Target.attachToTarget", {"targetId": pages[0]["targetId"], "flatten": True})
    session_id = attached.get("sessionId")

    # Enable the domains before navigating -- events fire as the navigation runs.
    request("Network.enable")
    request("Page.enable")

    # Navigate -- the one request whose status and DOM we collect.
    navigation = request("Page.navigate", {"url": url})
    if navigation.get("errorText"):
        raise _ChromeRenderError(_translate_network_error(navigation["errorText"], url))

    # Pump the buffered and incoming events until the load completes, an
    # HTTP error status appears (no DOM needed to report it), or time runs out.
    for message in buffered:
        process_event(message)
    buffered.clear()
    while status is None or not loaded:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if status is not None and status[0] >= 400:
            break
        try:
            message = json.loads(connection.recv(timeout=remaining))
        except TimeoutError:
            break
        process_event(message)

    # A network failure precedes any document response -- report it.
    if status is None:
        if failure is not None:
            raise _ChromeRenderError(_translate_network_error(failure, url))
        raise _ChromeRenderError("Page render timed out.")

    # An HTTP error status is the outcome -- the error page is not content.
    if status[0] >= 400:
        reason = status[1] or "request failed"
        raise _ChromeRenderError(f"HTTP {status[0]} {reason} for {url}")

    # Read the DOM -- the render product of the loaded page.
    evaluated = request(
        "Runtime.evaluate",
        {"expression": "document.documentElement.outerHTML", "returnByValue": True},
    )
    if "exceptionDetails" in evaluated:
        raise _ChromeRenderError("the page's JavaScript broke the DOM read.")
    dom = evaluated.get("result", {}).get("value")
    if not isinstance(dom, str):
        raise _ChromeRenderError("the DOM could not be read.")
    return dom


def _parser_for(content: str) -> str:
    """Return the bs4 parser features for the markup: XML for XML documents, HTML otherwise.

    The XML declaration is the reliable marker -- RSS feeds, sitemaps, and
    other XML documents carry it, HTML never does. Parsing XML with an HTML
    parser is unreliable and triggers XMLParsedAsHTMLWarning.
    """
    return "lxml-xml" if content.lstrip().startswith("<?xml") else "lxml"


def _parse_soup(content: str) -> tuple[Any, list[str]]:
    """Parse markup into a soup, collecting the parser's warnings.

    XML documents are parsed with the XML parser -- HTML-parsing them is
    unreliable. Returns the soup and one message per warning the parser
    emitted; the caller routes the messages to the owning agent, since a
    caught warning means the parse degraded and the result may not match
    expectations.
    """
    # Parse with the document-appropriate parser, capturing bs4's warnings
    # -- simplefilter("always") overrides any ignore filters for the span.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        soup = BeautifulSoup(content, _parser_for(content))
        diagnostics = [str(warning.message) for warning in caught]
    return soup, diagnostics


def _format_for_buffer(content: str) -> tuple[str, list[str]]:
    """Format content for storage in a buffer.

    - Tries to reformat JSON via json.loads + dumps(indent=2).
    - Tries to reformat HTML/XML via BeautifulSoup prettify, parsing XML
      documents with the XML parser.
    - Falls back to the original string if neither applies.

    Returns the formatted content and one message per parser warning --
    the caller routes them to the owning agent.
    """
    stripped = content.strip()
    if not stripped:
        return content, []

    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            return json.dumps(parsed, indent=2), []
        except Exception:
            pass

    try:
        soup, diagnostics = _parse_soup(content)
        return soup.prettify(), diagnostics
    except Exception:
        pass

    return content, []


def _web_scrape(html: str, tag: str, attr: str | list[str] | None = None) -> list[dict]:
    """Extract structured data from HTML using a tag name and optional attribute specifier.

    Args:
        html: raw HTML string
        tag: HTML tag name to match (e.g. "a", "img", "div")
        attr: None -> extract text content of each element as {"text": ...}
              str -> extract that attribute as {attr: value}
              list[str] -> extract multiple attributes as {a: v1, b: v2, ...}

    Returns:
        List of dicts, one per matched tag.
    """
    soup = BeautifulSoup(html, "lxml")
    results = []
    for elem in soup.find_all(tag):
        if attr is None:
            results.append({"text": elem.get_text(strip=True)})
        elif isinstance(attr, list):
            results.append({a: elem.get(a, "") for a in attr})
        else:
            results.append({attr: elem.get(attr, "")})
    return results
