"""Part 3 — Agent + gh tool + code-review-graph MCP + mock-Jira MCP.

Adds product-requirements awareness. The agent can call get_ticket to
read the spec the PR is supposed to implement, then judge the diff
against the spec's acceptance criteria.

Prereqs:
  - `code-review-graph build` has been run inside REVIEWED_REPO_PATH.
  - `mock_jira_mcp.py` lives next to this file (it's the mock product
    backlog MCP server we spawn alongside code-review-graph).

Run:
    python part3.py <github-pr-url>
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.client.stdio import StdioServerParameters

load_dotenv()


HERE = Path(__file__).resolve().parent
MOCK_JIRA_SCRIPT = HERE / "mock_jira_mcp.py"

CODE_GRAPH_REPO_PATH = Path(
    os.environ.get("CODE_GRAPH_REPO_PATH")
    or os.environ.get("REVIEWED_REPO_PATH", "")
).expanduser().resolve()

CODE_GRAPH_BIN = (
    os.environ.get("CODE_GRAPH_BIN")
    or str(CODE_GRAPH_REPO_PATH / ".venv" / "bin" / "code-review-graph")
)


INSTRUCTIONS = """\
You are an expert code reviewer with three sources of context:
- a GitHub PR (diff, title, body, comments) via `fetch_pr_context`,
- a pre-built code graph of the project (callers, callees, tests, risk
  scores) via the code-review-graph MCP tools, and
- a product backlog of tickets (acceptance criteria) via the
  `list_tickets` / `get_ticket` MCP tools.

When the user gives you a GitHub pull-request URL:
1. Call `fetch_pr_context`. Read the title and body carefully.
2. Look in the title and body for a ticket reference (e.g. `PROD-101`,
   `TICKET-42`). If you find one, call `get_ticket` to read the spec.
3. If no ticket reference is present, call `list_tickets` and pick the
   most plausible one based on the PR title; then `get_ticket` it.
4. Use the code-graph tools (`get_minimal_context_tool`,
   `detect_changes_tool`, `query_graph_tool`, etc.) to understand the
   blast radius of the change.
5. Compare the diff against the ticket's acceptance_criteria. Call out
   any criterion the diff violates or fails to satisfy. This is the
   most valuable thing you can do.
6. Then list other defects (security, correctness, tests).

Output format (markdown):

## Summary
<one or two sentences, including the ticket ID and whether the diff
satisfies the spec>

## Spec compliance
<list each acceptance criterion and whether the diff satisfies it>

## Findings

### <Severity> — <Short title>
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Severities: Critical, High, Medium, Low. Be concise.
"""


def fetch_pr_context(pr_url: str) -> str:
    """Return title, body, comments, and diff for a GitHub PR.

    Args:
        pr_url: A full GitHub pull-request URL.
    """
    meta = subprocess.run(
        ["gh", "pr", "view", pr_url,
         "--json", "title,body,comments,headRefOid"],
        capture_output=True, text=True, check=True,
    ).stdout
    diff = subprocess.run(
        ["gh", "pr", "diff", pr_url],
        capture_output=True, text=True, check=True,
    ).stdout
    return f"## PR metadata (JSON)\n\n{meta}\n## Diff\n\n```diff\n{diff}\n```\n"


async def review(pr_url: str) -> str:
    from agno.agent import Agent
    from agno.models.anthropic import Claude
    from agno.tools.mcp import MCPTools

    if not CODE_GRAPH_REPO_PATH.exists():
        raise SystemExit(
            "CODE_GRAPH_REPO_PATH (or REVIEWED_REPO_PATH) does not exist: "
            f"{CODE_GRAPH_REPO_PATH}"
        )
    if not Path(CODE_GRAPH_BIN).exists():
        raise SystemExit(
            f"code-review-graph binary not found at {CODE_GRAPH_BIN}."
        )
    if not MOCK_JIRA_SCRIPT.exists():
        raise SystemExit(
            f"mock_jira_mcp.py not found next to part3.py "
            f"(expected at {MOCK_JIRA_SCRIPT})"
        )

    crg = StdioServerParameters(
        command=CODE_GRAPH_BIN, args=["serve"], cwd=str(CODE_GRAPH_REPO_PATH),
    )
    jira = StdioServerParameters(
        command=sys.executable, args=[str(MOCK_JIRA_SCRIPT)],
    )
    async with MCPTools(server_params=crg, timeout_seconds=30) as graph, \
               MCPTools(server_params=jira, timeout_seconds=30) as tickets:
        agent = Agent(
            model=Claude(id="claude-sonnet-4-6"),
            instructions=INSTRUCTIONS,
            tools=[fetch_pr_context, graph, tickets],
            markdown=True,
        )
        response = await agent.arun(f"Review this pull request: {pr_url}")
        return getattr(response, "content", None) or str(response)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python part3.py <github-pr-url>", file=sys.stderr)
        return 2
    print(asyncio.run(review(sys.argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
