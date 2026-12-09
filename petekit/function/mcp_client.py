"""MCP client — MCP server connection management and remote function registration."""

from __future__ import annotations

import inspect
import json
import keyword
import re

from dataclasses import dataclass
from typing import Any, Callable

from mcp import Client
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp_types import TextContent, Tool

from peteos.oap.agentic_object import AgenticObject

from petekit.function.function_caller import FunctionCaller
from petekit.text.buffer_manager import Buffer, HookPoint, _create_buffer_implementation


# -------------------------------------------------------------------------------------------------------------------- #
# Constants                                                                                                          #
# -------------------------------------------------------------------------------------------------------------------- #


_MCP_CLIENT_SCOPE = "mcp:"
_MCP_CLIENT_DOC_BUFFER = "doc/mcp_client"
_MCP_CLIENT_STATUS_SUFFIX = ":status"
_MCP_CLIENT_TOOLS_SUFFIX = ":tools/"
_MCP_CLIENT_RESOURCES_SUFFIX = ":resources/"
_MCP_CLIENT_PROMPTS_SUFFIX = ":prompts/"
_MCP_CLIENT_DOC = f"""\
## MCP Client

Connect to MCP servers and use their tools as if they were local functions.

### Connection Configuration

Create one buffer per MCP connection at `mcp:<name>:config`.
There are two ways to configure a connection — URL mode or command mode.

#### URL mode — HTTP/SSE or WebSocket

```json
{{
  "url": "http://localhost:3000",
  "active": false
}}
```

- `url` --  required; the full URL to the MCP server (http, https, or ws)
- `active` --  write `true` to connect; write `false` to disconnect

Optional headers for URL mode:

```json
{{
  "url": "http://localhost:3000",
  "headers": {{"Authorization": "Bearer <token>"}},
  "active": false
}}
```

- `headers` --  optional; object of HTTP headers sent with every request
  to the server, e.g. for `Authorization`. Only valid with `url`.
  Changing `headers` while the connection is active reconnects it.

- `verify_ssl` --  optional; set `false` to disable TLS certificate
  verification, e.g. for self-signed servers. Only valid with `url`.
  Verification stays enabled unless explicitly disabled. Set this only
  on explicit user request; the connection logs a warning while disabled.
  Changing `verify_ssl` while the connection is active reconnects it.

- `mode` --  optional; the protocol negotiation policy. `auto` (the default)
  probes the server with `server/discover` before the handshake -- legacy
  servers that do not answer the probe add a connect-time wait and
  validation warnings. Set `legacy` to go straight to the `initialize`
  handshake.

#### Command mode — stdio (subprocess)

```json
{{
  "command": "python",
  "args": ["-m", "my_mcp_server"],
  "active": false
}}
```

- `command` --  required; the executable to run
- `args` --  required; the command-line arguments passed to the executable
- `active` --  write `true` to connect; write `false` to disconnect

### Status

When a connection is active, a status buffer is created at
`mcp:<name>:status`. It is updated automatically and lists everything
available through the connection:

```json
{{
  "status": "connected",
  "tools": ["search_books", "lookup_book"],
  "resources": ["catalog::genres"],
  "prompts": ["recommend"]
}}
```

You can read this buffer to discover what functions, resources, and prompts
are available. Do not write to this buffer manually — it is
automatically maintained.

### Tools

Each tool from the MCP server is registered as a local callable.
Functions are registered under their full buffer name:
`mcp:<name>:tools/<tool_name>`.

Read the status buffer to get the list of available tool short names, then
read each tool's detail buffer at `mcp:<name>:tools/<tool_name>` for the full
function name to pass to `call_function`.

Call it using the full buffer name. For example:
`call_function("mcp:playwright:tools/browser_close", {{}})`.

If the connection is not active when you call a tool, you get an error.
Reconnect by setting `active` to `true` in the config buffer.

### Resources

Resources are read-only data objects exposed by the MCP server.
Read the status buffer to learn which resources are available.
Use `call_function` to fetch a resource, or read its detail buffer directly.

### Prompts

Prompts are pre-built prompt templates with arguments.
Read the status buffer to learn which prompts are available.
Render a prompt by calling it with the required arguments.

### Disconnect

Set `active` to `false` in `mcp:<name>:config` to close the connection.
The config and status buffers remain; the status buffer is updated to
`"status": "disconnected"`.

### Reconnect

Set `active` to `true` in `mcp:<name>:config` to open the connection again.
The status buffer is updated to `"status": "connected"` and all tools,
resources, and prompts are re-registered.

MCPClient logs diagnostics to the log channel `log/mcp_client` -- errors,
warnings, and connection lifecycle events. The channel's behavior (severity
threshold, agent alerts, terminal mirror) is configured on
`log/mcp_client[log]`; see `doc/logohr`.
"""


# -------------------------------------------------------------------------------------------------------------------- #
# Utils                                                                                                             #
# -------------------------------------------------------------------------------------------------------------------- #


def _exception_reason(e: BaseException) -> str:
    """Return a human-readable reason for the exception.

    Unwraps one ExceptionGroup level so the log shows the cause instead of
    anyio's generic TaskGroup message.
    """
    # Unwrap the first sub-exception when the error is a TaskGroup wrap.
    if isinstance(e, BaseExceptionGroup) and e.exceptions:
        return str(e.exceptions[0]) or type(e.exceptions[0]).__name__

    # Plain exceptions carry their own message.
    return str(e) or type(e).__name__


def _sanitize_param_name(name: str) -> str:
    """Map an MCP tool parameter name to a valid Python keyword-argument name.

    JSON Schema property names may contain characters or words that are not
    valid Python identifiers (e.g. the keyword `as` or `content-type`).
    Invalid names are rewritten with underscores; the wrapper maps the
    sanitized name back to the original when calling the tool.
    """
    sanitized = re.sub(r"\W", "_", name)
    if keyword.iskeyword(sanitized) or not sanitized[0].isidentifier():
        sanitized = f"{sanitized}_"
    return sanitized


@dataclass
class _ConnectionContext:
    """Holds the entered MCP Client and its session for the lifetime of a connection.

    The client is entered once in _open_mcp_client and exited once in _close_mcp_client.
    Callers (e.g. the tool wrapper) use ctx.session to make calls without re-entering.
    http_client optionally holds the entered custom HTTP client used by a URL-mode
    connection; it is exited after the MCP client on teardown.
    """
    client: Client
    session: ClientSession
    http_client: Any = None


async def _on_session_terminated(
    mcp_client: MCPClient,
    name: str,
) -> None:
    """Mark the connection as disconnected and inactive after a session error.

    Writes "disconnected" to the status buffer and "active: false" to the config
    buffer so the agent can inspect both and reconnect by setting active back to true.
    """
    # Write disconnected status to the status buffer.
    status_name = _status_buffer_name(name)
    status_buffer = mcp_client.get_buffer(status_name)
    if status_buffer is not None:
        try:
            status = json.loads(status_buffer.get_text() or "{}")
        except json.JSONDecodeError:
            status = {}
        status["status"] = "disconnected"
        await _create_buffer_implementation(
            mcp_client,
            status_name,
            json.dumps(status, indent=2, ensure_ascii=False),
            True,
            None,
            [_config_buffer_name(name)],
        )

    # Write inactive flag to the config buffer.
    config_name = _config_buffer_name(name)
    config_buffer = mcp_client.get_buffer(config_name)
    if config_buffer is not None:
        try:
            config = json.loads(config_buffer.get_text() or "{}")
        except json.JSONDecodeError:
            config = {}
        config["active"] = False
        await mcp_client.create_buffer(
            config_name,
            text=json.dumps(config, indent=2, ensure_ascii=False),
            overwrite=True,
        )


async def _exit_connection_context(ctx: _ConnectionContext) -> None:
    """Exit the MCP client and any custom HTTP client, swallowing teardown errors.

    The MCP client is exited first, then the optional HTTP client in reverse
    entry order. Every exception is ignored so teardown never aborts cleanup.
    """
    try:
        await ctx.client.__aexit__(None, None, None)
    except Exception:
        pass

    if ctx.http_client is not None:
        try:
            await ctx.http_client.__aexit__(None, None, None)
        except Exception:
            pass


def _config_buffer_name(name: str) -> str:
    # Derive the canonical config buffer name for the given connection name.
    return f"{_MCP_CLIENT_SCOPE}{name}:config"


def _status_buffer_name(name: str) -> str:
    # Derive the canonical status buffer name for the given connection name.
    return f"{_MCP_CLIENT_SCOPE}{name}:status"


def _tool_buffer_name(name: str, tool_name: str) -> str:
    # Derive the canonical buffer name for a single tool in a connection.
    return f"{_MCP_CLIENT_SCOPE}{name}{_MCP_CLIENT_TOOLS_SUFFIX}{tool_name}"


def _resource_buffer_name(name: str, resource_name: str) -> str:
    # Derive the canonical buffer name for a single resource in a connection.
    return f"{_MCP_CLIENT_SCOPE}{name}{_MCP_CLIENT_RESOURCES_SUFFIX}{resource_name}"


def _prompt_buffer_name(name: str, prompt_name: str) -> str:
    # Derive the canonical buffer name for a single prompt in a connection.
    return f"{_MCP_CLIENT_SCOPE}{name}{_MCP_CLIENT_PROMPTS_SUFFIX}{prompt_name}"


def _read_config(config_buffer: Any) -> dict | str:
    """Parse a config buffer as JSON and return the dict, or an error string on failure."""
    # Attempt to parse the buffer text as JSON; report the error if it fails.
    try:
        config = json.loads(config_buffer.get_text() or "{}")
    except json.JSONDecodeError as e:
        return f"config is not valid JSON: {e}"

    # Reject the parse if the result is not a JSON object.
    if not isinstance(config, dict):
        return "config must be a JSON object"

    return config


async def _open_mcp_client(
    mcp_client: MCPClient,
    name: str,
    config: dict,
) -> None:
    """Open and register an MCP connection for the given connection name and config.

    The config must contain either a `url` or a `command` with `args`.
    In URL mode the config may additionally carry a `headers` object whose
    entries are sent as HTTP headers on every request to the server.
    Stores the connection context in mcp_client._connections[name].
    The connection is established by entering the client context.
    """
    http_client: Any = None

    # Determine which transport mode applies based on the config fields.
    if "url" in config:
        # URL mode — HTTP/SSE; construct with the URL string.
        url = config["url"]

        # When headers are configured or verification is disabled, build a
        # custom HTTP client and enter it so its connections are managed.
        # The SDK helper applies the MCP-recommended timeouts; a bare
        # AsyncClient would default to a 5s total timeout that breaks SSE.
        headers = config.get("headers")
        verify_ssl = config.get("verify_ssl", True)
        if headers or not verify_ssl:
            http_client = create_mcp_http_client(headers=headers)

            # When verification is disabled, swap the transport for one that
            # skips certificate validation, and log the downgrade loudly.
            if not verify_ssl:
                http_client._transport = http_client._transport.__class__(verify=False)
                await mcp_client.log("mcp_client", "warning", f"connection '{name}' has SSL certificate verification disabled (verify_ssl=false)")

            await http_client.__aenter__()
            client = Client(streamable_http_client(url, http_client=http_client), mode=config.get("mode", "auto"))
        else:
            client = Client(url, mode=config.get("mode", "auto"))
    else:
        # Command mode — stdio (subprocess); construct with StdioServerParameters.
        command = config["command"]
        args = config.get("args", [])
        params = StdioServerParameters(command=command, args=args)
        client = Client(params, mode=config.get("mode", "auto"))

    # Log the lifecycle event so the agent's log stream tells the connection story.
    await mcp_client.log("mcp_client", "info", f"connection '{name}' opening")

    # Enter the client context and store the connection context on success.
    # On failure, unwind the custom HTTP client so no connection is leaked.
    try:
        await client.__aenter__()
    except Exception as e:
        # Log the real cause; anyio TaskGroups hide it behind a generic message.
        await mcp_client.log("mcp_client", "error", f"connection '{name}' failed to open: {_exception_reason(e)}")

        if http_client is not None:
            try:
                await http_client.__aexit__(type(client), client, None)
            except Exception:
                pass
        raise
    mcp_client._connections[name] = _ConnectionContext(client, client.session, http_client)

    # Attribute the negotiation outcome to the connection -- a legacy server
    # that rejects the protocol probe would otherwise stay anonymous when its
    # own stderr explains the fallback.
    session = client.session
    if getattr(session, "initialize_result", None) is not None and getattr(session, "discover_result", None) is None:
        await mcp_client.log("mcp_client", "warning", f"connection '{name}': legacy server -- protocol probe rejected, initialize handshake used")

    # List available tools, resources, and prompts from the connected MCP server.
    caps = client.server_capabilities
    tools = (await client.session.list_tools()).tools if caps.tools else []
    resources = (await client.session.list_resources()).resources if caps.resources else []
    prompts = (await client.session.list_prompts()).prompts if caps.prompts else []

    # Collect the full buffer names of all items for the status summary buffer.
    tool_names = [_tool_buffer_name(name, t.name) for t in tools]
    resource_names = [_resource_buffer_name(name, r.name) for r in resources]
    prompt_names = [_prompt_buffer_name(name, p.name) for p in prompts]

    # Log the opened connection with the discovered item counts.
    await mcp_client.log("mcp_client", "info", f"connection '{name}' opened: {len(tool_names)} tools, {len(resource_names)} resources, {len(prompt_names)} prompts")
    status_content = {
        "status": "connected",
        "tools": tool_names,
        "resources": resource_names,
        "prompts": prompt_names,
    }

    # Write the status summary buffer at mcp:<name>:status.
    status_name = _status_buffer_name(name)
    status_result = await _create_buffer_implementation(
        mcp_client,
        status_name,
        json.dumps(status_content, indent=2, ensure_ascii=False),
        True,
        None,
        [_config_buffer_name(name)],
    )
    if not status_result.get("ok"):
        await mcp_client.log("mcp_client", "error", f"failed to create status buffer '{status_name}': {status_result.get('error')}")

    # For each tool, create a detail buffer at mcp:<name>:tools/<tool_name>.
    # Serialize the tool object directly and write it as JSON.
    for tool in tools:
        # Register the tool as a callable in the function manager. A failure
        # is logged and skipped so one broken tool cannot abort registration
        # of the remaining tools on the connection.
        func_name = tool.name
        tool_buffer_name = _tool_buffer_name(name, func_name)
        try:
            wrapper = _make_mcp_tool_callable(mcp_client, name, func_name, tool)
        except Exception as e:
            await mcp_client.log("mcp_client", "error", f"failed to build callable for tool '{func_name}': {e}")
            continue
        create_result = await mcp_client.create_function(
            tool_buffer_name,
            wrapper,
            tool.description or wrapper.__doc__,
            tool.description or "",
            [tool_buffer_name],
        )
        if not create_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to register function '{func_name}': {create_result.get('error')}")

        # Write the tool detail buffer at mcp:<name>:tools/<tool_name>.
        tool_result = await _create_buffer_implementation(
            mcp_client,
            tool_buffer_name,
            json.dumps(tool.model_dump(), indent=2, ensure_ascii=False),
            True,
            None,
            [_config_buffer_name(name)],
        )
        if not tool_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to create tool buffer '{tool_buffer_name}': {tool_result.get('error')}")

    # For each resource, create a detail buffer at mcp:<name>:resources/<resource_name>.
    # Serialize the resource object directly and write it as JSON.
    for resource in resources:
        resource_name = _resource_buffer_name(name, resource.name)
        resource_result = await _create_buffer_implementation(
            mcp_client,
            resource_name,
            json.dumps(resource.model_dump(), indent=2, ensure_ascii=False),
            True,
            None,
            [_config_buffer_name(name)],
        )
        if not resource_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to create resource buffer '{resource_name}': {resource_result.get('error')}")

    # For each prompt, create a detail buffer at mcp:<name>:prompts/<prompt_name>.
    # Serialize the prompt object directly and write it as JSON.
    for prompt in prompts:
        prompt_name = _prompt_buffer_name(name, prompt.name)
        prompt_result = await _create_buffer_implementation(
            mcp_client,
            prompt_name,
            json.dumps(prompt.model_dump(), indent=2, ensure_ascii=False),
            True,
            None,
            [_config_buffer_name(name)],
        )
        if not prompt_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to create prompt buffer '{prompt_name}': {prompt_result.get('error')}")

    return


async def _close_mcp_client(
    mcp_client: MCPClient,
    name: str,
) -> None:
    """Close the given MCP connection gracefully.

    Pops the connection context from the registry, reads the status buffer to
    enumerate all registered tools, resources, and prompts, then removes their
    system buffers before exiting the connection.
    """
    # Pop the connection context from the registry; it is gone regardless of
    # what happens during teardown below.
    ctx = mcp_client._connections.pop(name, None)

    # Locate the status buffer for this connection.
    status_name = _status_buffer_name(name)
    status_buffer = mcp_client.get_buffer(status_name)

    # If no status buffer exists, proceed directly to closing the connection.
    if status_buffer is None:
        # Exit the client context; ignore any exception during teardown.
        if ctx is not None:
            await _exit_connection_context(ctx)
        return

    # Parse the status buffer as JSON to read the registered function names.
    try:
        status = json.loads(status_buffer.get_text() or "{}")
    except json.JSONDecodeError:
        # Exit the client context; ignore any exception during teardown.
        if ctx is not None:
            await _exit_connection_context(ctx)
        return

    # Drop each tool buffer at mcp:<name>:tools/<tool_name>.
    # Status already contains full buffer names, so use them directly.
    tool_names = status.get("tools", [])

    # Unregister each tool from the function manager and drop its detail buffer.
    for tool_buffer_name in tool_names:
        drop_func_result = await mcp_client.drop_function(tool_buffer_name)

        # Log an error if the function could not be unregistered.
        if not drop_func_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to unregister function '{tool_buffer_name}': {drop_func_result.get('error')}")

        # Drop the tool detail buffer from the buffer manager.
        drop_result = await mcp_client.drop_buffer(tool_buffer_name)

        # Log an error if the buffer could not be dropped.
        if not drop_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to drop tool buffer '{tool_buffer_name}': {drop_result.get('error')}")

    # Drop each resource buffer at mcp:<name>:resources/<resource_name>.
    # Status already contains full buffer names, so use them directly.
    resource_names = status.get("resources", [])
    for resource_buffer_name in resource_names:
        drop_result = await mcp_client.drop_buffer(resource_buffer_name)

        # Log an error if the buffer could not be dropped.
        if not drop_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to drop resource buffer '{resource_buffer_name}': {drop_result.get('error')}")

    # Drop each prompt buffer at mcp:<name>:prompts/<prompt_name>.
    # Status already contains full buffer names, so use them directly.
    prompt_names = status.get("prompts", [])
    for prompt_buffer_name in prompt_names:
        drop_result = await mcp_client.drop_buffer(prompt_buffer_name)

        # Log an error if the buffer could not be dropped.
        if not drop_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to drop prompt buffer '{prompt_buffer_name}': {drop_result.get('error')}")

    # Update the status buffer to mark the connection as closed; keep it for reference.
    status["status"] = "disconnected"
    status_update_result = await mcp_client.create_buffer(
        status_name,
        text=json.dumps(status, indent=2, ensure_ascii=False),
        overwrite=True,
    )
    if not status_update_result.get("ok"):
        await mcp_client.log("mcp_client", "error", f"failed to update status buffer to closed '{status_name}': {status_update_result.get('error')}")

    # Log the lifecycle event so the agent's log stream tells the connection story.
    await mcp_client.log("mcp_client", "info", f"connection '{name}' closed")

    # Exit the client context; ignore any exception during teardown.
    if ctx is not None:
        await _exit_connection_context(ctx)


def _make_mcp_tool_callable(
    mcp_client: MCPClient,
    name: str,
    tool_name: str,
    tool: Tool,
) -> Callable:
    """Factory producing a callable that forwards to session.call_tool at call time.

    The returned closure captures the connection name and the tool name.
    At call time it looks up the live connection context from
    mcp_client._connections[name] and forwards the call to ctx.session.call_tool.
    """
    async def wrapper(**kwargs: Any) -> Any:
        # Look up the live connection context for this connection at call time.
        ctx = mcp_client._connections.get(name)
        if ctx is None:
            raise RuntimeError(f"MCP connection '{name}' is not active")

        # Map sanitized keyword-argument names back to the tool's original
        # parameter names before forwarding to the server.
        tool_kwargs = {tool_param_map.get(k, k): v for k, v in kwargs.items()}

        # Call the tool on the server; on session termination, mark the
        # connection as disconnected and inactive so the agent can observe
        # and reconnect, then re-raise with instructions.
        try:
            result = await ctx.client.call_tool(tool_name, tool_kwargs)
        except Exception as e:
            await mcp_client.log("mcp_client", "error", f"call_tool '{tool_name}' failed in session '{name}': {e}")
            await _on_session_terminated(mcp_client, name)
            raise RuntimeError(
                f"MCP session '{name}' terminated. "
                f"Check status at mcp:{name}:status. "
                f"Set 'active' to true in mcp:{name}:config to reconnect."
            )

        # If the tool itself reported an error, raise its content as text.
        if result.is_error:
            raise RuntimeError(
                result.content[0].text if result.content else "MCP tool error"
            )

        # Extract plain text from content blocks and return a dict with
        # both raw content and structured content for the caller.
        text_parts = [block.text for block in result.content if isinstance(block, TextContent)]
        if result.structured_content is None:
            return "\n\n".join(text_parts)
        else:
            return {"content": text_parts, "structured_content": result.structured_content}

    # Describe the signature buffer so the agent can read the tool's parameter schema.
    tool_buffer_name = _tool_buffer_name(name, tool_name)
    wrapper.__doc__ = (
        f"Calls the MCP tool '{tool_name}' on connection '{name}'.\n"
        f"The tool's parameter signature is described in the buffer: {tool_buffer_name}"
    )

    # Build the wrapper signature from the tool's input schema. Parameter
    # names are sanitized to valid Python identifiers; the mapping is applied
    # in reverse at call time to recover the tool's original names.
    params = []
    for pname, pinfo in tool.input_schema.get("properties", {}).items():
        default = pinfo.get("default")
        params.append(
            inspect.Parameter(
                _sanitize_param_name(pname),
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
            )
        )
    wrapper.__signature__ = inspect.Signature(params)

    # Map sanitized wrapper parameter names back to the tool's original names.
    tool_param_map = {
        _sanitize_param_name(pname): pname
        for pname in tool.input_schema.get("properties", {})
    }

    # ------------------------------------------------------------------------ #
    # TODO (future): wire __annotations__ for type-safe signature introspection   #
    # ------------------------------------------------------------------------ #
    # The wrapper carries only names and defaults in __signature__.
    # The FunctionManager currently does no type validation on call.
    # To enable it, derive __annotations__ from tool.inputSchema types:
    #
    #   JSON Schema type -> Python type:
    #     "string"  -> str
    #     "number"  -> float
    #     "integer" -> int
    #     "boolean" -> bool
    #     "object"  -> dict
    #     "array"   -> list
    #     "null"    -> NoneType
    #
    # Build the mapping and assign it:
    #
    #   _TYPE_MAP = {"string": str, "number": float, "integer": int,
    #                "boolean": bool, "object": dict, "array": list, "null": type(None)}
    #   wrapper.__annotations__ = {
    #       pname: _TYPE_MAP[pinfo.get("type", "string")]
    #       for pname, pinfo in tool.input_schema.get("properties", {}).items()
    #   }
    #
    # Once __annotations__ is set, inspect.signature(wrapper) carries
    # per-parameter .annotation so the FunctionManager or any caller can
    # validate types before forwarding kwargs to call_tool.
    # See also: inspect.signature, __annotations__, Parameter.annotation.

    return wrapper


# -------------------------------------------------------------------------------------------------------------------- #
# Hooks                                                                                                            #
# -------------------------------------------------------------------------------------------------------------------- #


async def _before_update_config(
    mcp_client: MCPClient,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Called before a config buffer is updated or first created.

    Validates that the new configuration buffer holds a valid JSON object
    with either a url or a command+args pair, and a boolean active flag.
    old_buffer is None on first creation.
    Returns None to allow the update, or an error string to reject it.
    """
    # Parse the buffer as a config dict; propagate any parse error.
    result = _read_config(new_buffer)
    if isinstance(result, str):
        return result
    config = result

    # Require exactly one of url or command to be present.
    has_url = "url" in config
    has_command = "command" in config
    if has_url and has_command:
        return "config must contain either 'url' or 'command', not both"
    if not has_url and not has_command:
        return "config must contain either 'url' or 'command'"

    # Validate url mode: url must be a non-empty string.
    if has_url:
        url = config.get("url", "")

        # Reject if url is absent or empty after stripping whitespace.
        if not isinstance(url, str) or not url.strip():
            return "config must contain a non-empty 'url' string"

    # Validate headers: must be an object with string keys and string values,
    # and only meaningful in url mode.
    if "headers" in config:
        headers = config.get("headers")

        # Reject when headers is absent or not a JSON object.
        if not isinstance(headers, dict):
            return "config 'headers' must be an object with string keys and values"

        # Reject when any key or value is not a string.
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
            return "config 'headers' must be an object with string keys and values"

        # Headers only apply to HTTP transports; reject them in command mode.
        if not has_url:
            return "config 'headers' is only valid with 'url'"

    # Validate command mode: command must be a non-empty string, args must be a list of strings.
    if has_command:
        command = config.get("command", "")

        # Reject if command is absent or empty after stripping whitespace.
        if not isinstance(command, str) or not command.strip():
            return "config must contain a non-empty 'command' string"

        # Read the args list from the config.
        args = config.get("args", None)

        # Reject if args is absent or not a list.
        if not isinstance(args, list):
            return "config must contain an 'args' list"

        # Reject if any element in args is not a string.
        if not all(isinstance(a, str) for a in args):
            return "config 'args' must be a list of strings"

    # Validate verify_ssl: must be a boolean when present, and only meaningful in url mode.
    if "verify_ssl" in config:
        verify_ssl = config.get("verify_ssl")

        # Reject when verify_ssl is not a boolean.
        if not isinstance(verify_ssl, bool):
            return "config 'verify_ssl' must be a boolean"

        # TLS verification only applies to HTTP transports; reject it in command mode.
        if not has_url:
            return "config 'verify_ssl' is only valid with 'url'"

    # Validate mode: the protocol negotiation policy -- 'auto' probes
    # server/discover before the handshake, 'legacy' goes straight to
    # initialize. Legacy servers that answer the probe with validation
    # noise should set 'legacy' to skip the connect-time wait.
    if "mode" in config:
        mode = config.get("mode")

        # Reject when mode is not a known negotiation policy.
        if mode not in ("auto", "legacy"):
            return "config 'mode' must be 'auto' or 'legacy'"

    # Require the active field as a boolean.
    if "active" not in config or not isinstance(config.get("active"), bool):
        return "config must contain a boolean 'active' field"

    # All checks passed — allow the update to proceed.
    return None


async def _after_update_config(
    mcp_client: MCPClient,
    old_buffer: Buffer | None,
    new_buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Called after a config buffer is updated or first created.

    When the active flag is true, opens the connection.
    When the URL, command, or headers change, closes and reopens the connection.
    When the active flag becomes false, closes the connection.
    old_buffer is None on first creation.
    """
    # Parse the old config buffer if one exists; log and return if it is corrupt.
    old_config: dict = {}
    if old_buffer is not None:
        old_config = _read_config(old_buffer)
        if isinstance(old_config, str):
            await self.log("mcp_client", "error", f"failed to parse the old config: {old_config}")
            return None

    # Parse the new config buffer; abort if it is corrupt.
    new_config = _read_config(new_buffer)
    if isinstance(new_config, str):
        await self.log("mcp_client", "error", f"failed to parse the config: {new_config}")
        return None

    # Derive the connection name from the buffer name.
    config_name = new_buffer.name
    connection_name = config_name.removeprefix(_MCP_CLIENT_SCOPE).removesuffix(":config")

    # Read the active flag, URL, command, headers, and SSL verification from both configs.
    old_active = old_config.get("active", False)
    new_active = new_config.get("active", False)
    old_url = old_config.get("url")
    new_url = new_config.get("url")
    old_command = old_config.get("command")
    new_command = new_config.get("command")
    old_headers = old_config.get("headers")
    new_headers = new_config.get("headers")
    old_verify = old_config.get("verify_ssl", True)
    new_verify = new_config.get("verify_ssl", True)

    # Detect a transport change: URL vs command, their values, or the
    # configured headers or SSL verification changed.
    transport_changed = (old_url != new_url) or (old_command != new_command) or (old_headers != new_headers) or (old_verify != new_verify)

    # If the connection is not active and the new state is also not active, do nothing.
    if not new_active and not old_active:
        return None

    # If the connection was active and is now inactive, close it.
    if old_active and not new_active:
        existing_ctx = mcp_client._connections.get(connection_name)
        if existing_ctx is not None:
            await _close_mcp_client(mcp_client, connection_name)
        return None

    # If the connection is now active, open a new connection when needed.
    if new_active:
        if transport_changed or not old_active:
            # A transport change occurred, or this is a fresh activation (which
            # may follow a session termination that left a dead context behind) —
            # close any existing connection first, then open a new one.
            existing_ctx = mcp_client._connections.get(connection_name)
            if existing_ctx is not None:
                await _close_mcp_client(mcp_client, connection_name)

            # Open a new connection with the updated config.
            await _open_mcp_client(mcp_client, connection_name, new_config)

        # else: already active and nothing changed — keep the existing connection
        # so a rewritten config does not leak the previous connection context.

    return None


async def _after_drop_config(
    mcp_client: MCPClient,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Called after a config buffer is dropped.

    Closes the MCP connection if one exists, removes it from the connections
    registry, and drops the associated status buffer.
    """
    # Derive the connection name from the dropped config buffer name.
    # The config buffer is mcp:<name>:config.
    config_name = buffer.name
    connection_name = config_name.removeprefix(_MCP_CLIENT_SCOPE).removesuffix(":config")

    # Close the connection and remove it from the registry.
    existing_ctx = mcp_client._connections.get(connection_name)
    if existing_ctx is not None:
        await _close_mcp_client(mcp_client, connection_name)

    # Drop the associated status buffer if it still exists.
    status_name = _status_buffer_name(connection_name)
    status_exists = mcp_client.get_buffer(status_name)
    if status_exists is not None:
        drop_result = await mcp_client.drop_buffer(status_name)
        if not drop_result.get("ok"):
            await mcp_client.log("mcp_client", "error", f"failed to drop status buffer '{status_name}': {drop_result.get('error')}")

    return None


async def _before_drop_status(
    mcp_client: MCPClient,
    buffer: Buffer,
    args: dict[str, Any],
) -> str | None:
    """Called before a status buffer is dropped.

    Rejects the drop if the associated config buffer still exists.
    Status buffers are system-maintained and must not be dropped manually.
    """
    # Derive the connection name from the status buffer name.
    # The status buffer is mcp:<name>:status, so we strip the prefix and :status suffix.
    buffer_name = buffer.name
    if not buffer_name.endswith(":status"):
        # This should never happen — the hook pattern already enforces the suffix.
        # Log the anomaly and return an internal error so it is never silently swallowed.
        await mcp_client.log("mcp_client", "error", f"_before_drop_status received non-status buffer '{buffer_name}' — hook pattern may be wrong")
        return "internal error: _before_drop_status received a non-status buffer"
    name = buffer_name.removeprefix(_MCP_CLIENT_SCOPE).removesuffix(":status")

    # Locate the associated config buffer; if it still exists, reject the drop.
    config_name = _config_buffer_name(name)
    if mcp_client.get_buffer(config_name) is not None:
        return (
            f"you cannot drop {buffer_name} — "
            f"it is a system buffer that is automatically maintained while "
            f"{config_name} exists"
        )

    return None


# -------------------------------------------------------------------------------------------------------------------- #
# MCPClient                                                                                                        #
# -------------------------------------------------------------------------------------------------------------------- #


class MCPClient(FunctionCaller, AgenticObject):
    """I connect to MCP servers and expose their tools as callable functions.
    `doc/mcp_client` holds details.
    """

    def __init__(self, **kwargs: Any) -> None:
        # Inherit the parent constructor to initialise the FunctionCaller base.
        super().__init__(**kwargs)

        # Seed the doc buffer with the module documentation.
        self._create_buffer(_MCP_CLIENT_DOC_BUFFER, text=_MCP_CLIENT_DOC)

        # Initialise the connections registry as an empty name-to-client map.
        self._connections: dict[str, _ConnectionContext] = {}

        # Register the BEFORE hook on config buffers to validate host, port, active.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_UPDATE_BUFFER,
            "mcp_validate_config",
            rf"^{_MCP_CLIENT_SCOPE}.+:config$",
            _before_update_config,
            apply_to_existing=True,
        )

        # Also register on first creation  --  the CREATE signature takes 3 args
        # so a lambda bridges the gap by inserting None for old_buffer.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_CREATE_BUFFER,
            "mcp_validate_config",
            rf"^{_MCP_CLIENT_SCOPE}.+:config$",
            lambda bm, new_buffer, args: _before_update_config(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Register the AFTER hook on config buffers to trigger connect/disconnect.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_UPDATE_BUFFER,
            "mcp_connect_config",
            rf"^{_MCP_CLIENT_SCOPE}.+:config$",
            _after_update_config,
            apply_to_existing=True,
        )

        # Also register on first creation with the same lambda bridge.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_CREATE_BUFFER,
            "mcp_connect_config",
            rf"^{_MCP_CLIENT_SCOPE}.+:config$",
            lambda bm, new_buffer, args: _after_update_config(bm, None, new_buffer, args),
            apply_to_existing=True,
        )

        # Register the AFTER_DROP hook on config buffers to handle teardown.
        self.register_buffer_pattern_hook(
            HookPoint.AFTER_DROP_BUFFER,
            "mcp_drop_config",
            rf"^{_MCP_CLIENT_SCOPE}.+:config$",
            _after_drop_config,
            apply_to_existing=True,
        )

        # Register the BEFORE_DROP hook on status buffers for pre-drop validation.
        self.register_buffer_pattern_hook(
            HookPoint.BEFORE_DROP_BUFFER,
            "mcp_drop_status",
            rf"^{_MCP_CLIENT_SCOPE}.+:status$",
            _before_drop_status,
            apply_to_existing=True,
        )
