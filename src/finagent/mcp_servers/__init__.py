"""Mock back-office systems exposed over MCP.

Server factories live in their own modules (`core_banking`, `orders`) and are not
imported here, so `python -m finagent.mcp_servers.<name>` runs cleanly over stdio.
"""

from finagent.mcp_servers.confirmation import ConfirmationGate
from finagent.mcp_servers.mock_data import MockBackend

__all__ = ["ConfirmationGate", "MockBackend"]
