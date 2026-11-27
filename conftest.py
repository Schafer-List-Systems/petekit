"""Pytest bootstrap for the petekit test suite."""

import asyncio
import sys
from pathlib import Path

# Make the repository root importable so `import petekit` resolves regardless
# of where pytest was started from.
sys.path.insert(0, str(Path(__file__).parent))


# Import petekit inside a running event loop: peteos.chatbot's import-time
# bootstrap probes the configured model backends over HTTP, which kills the
# whole suite with a ConnectTimeout whenever they are unreachable. Inside a
# running loop the bootstrap is skipped -- unit tests never need live
# chatbots, so an empty backend registry is the correct state.
async def _import_petekit() -> None:
    import petekit  # noqa: F401


asyncio.run(_import_petekit())
