"""Mock Jira MCP server.

A tiny stdio MCP server with hardcoded "tickets" used by part3.py and
later parts. This is a teaching device — swap in a real Atlassian MCP
server (mcp-atlassian, mcp-server-jira, etc.) for production.

PROD-101 is deliberately written to contradict the demo PR
(amitkverma/Code-Review-Eval-CodeAnt#1): the spec requires a NEW
`org_approver` role; the PR instead grants cross-team approval power
to existing `manager` and `owner` roles. The agent's job is to spot
that mismatch.

Run directly:
    python mock_jira_mcp.py
"""
from __future__ import annotations

import asyncio
import json
import sys


TICKETS = {
    "PROD-101": {
        "id": "PROD-101",
        "title": "Allow cross-team expense approval for org-level approvers",
        "status": "In Progress",
        "summary": (
            "Expense approvals are currently scoped to the approver's own "
            "team. Org-level approvers (finance lead, controller) need to "
            "approve expenses across teams."
        ),
        "acceptance_criteria": [
            "Introduce a NEW `org_approver` role that may approve expenses on any team.",
            "Existing `manager` and `owner` roles MUST keep their team-scoped behaviour and MUST NOT gain cross-team approval power.",
            "Cross-team approvals MUST be logged with both the approver's team and the expense's team.",
            "Add tests for: same-team approval, cross-team approval by `org_approver`, cross-team approval BLOCKED for team-scoped `manager`/`owner`.",
        ],
    },
    "PROD-102": {
        "id": "PROD-102",
        "title": "Daily approved-expense digest email",
        "status": "To Do",
        "summary": "Email finance team each morning with the prior day's approved expenses.",
        "acceptance_criteria": [
            "Runs daily at 09:00 UTC.",
            "Includes only status=approved expenses from the previous 24h.",
            "Email body contains total amount and per-team breakdown.",
        ],
    },
}


def _ticket_summary(t: dict) -> dict:
    return {"id": t["id"], "title": t["title"], "status": t["status"]}


async def serve() -> None:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    import mcp.types as types

    server = Server("mock-jira")

    @server.list_tools()
    async def _list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="list_tickets",
                description="List all product tickets (id, title, status).",
                inputSchema={"type": "object", "properties": {}, "required": []},
            ),
            types.Tool(
                name="get_ticket",
                description=(
                    "Fetch one ticket by ID. Returns title, status, "
                    "summary, and acceptance_criteria."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {"ticket_id": {"type": "string"}},
                    "required": ["ticket_id"],
                },
            ),
        ]

    @server.call_tool()
    async def _call(name: str, arguments: dict) -> list[types.TextContent]:
        if name == "list_tickets":
            payload = [_ticket_summary(t) for t in TICKETS.values()]
        elif name == "get_ticket":
            tid = arguments.get("ticket_id", "")
            payload = TICKETS.get(tid) or {"error": f"ticket {tid!r} not found"}
        else:
            payload = {"error": f"unknown tool {name!r}"}
        return [types.TextContent(type="text", text=json.dumps(payload, indent=2))]

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    sys.exit(asyncio.run(serve()) or 0)
