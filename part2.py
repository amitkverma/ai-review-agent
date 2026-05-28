"""Part 2 — Agent + gh-CLI tool + code-review-graph MCP server.

Adds a structural code graph to Part 1. Instead of reading files
ad-hoc, the agent queries a pre-built code graph (callers, callees,
blast radius, tests) via the code-review-graph MCP server.

Prereq: run `code-review-graph build` once inside CODE_GRAPH_REPO_PATH.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.client.stdio import StdioServerParameters

from agno.agent import Agent
from agno.models.anthropic import Claude
from agno.tools.mcp import MCPTools

load_dotenv()


CODE_GRAPH_REPO_PATH = Path(
    os.environ.get("CODE_GRAPH_REPO_PATH")
    or os.environ.get("REVIEWED_REPO_PATH", "")
).expanduser().resolve()

CODE_GRAPH_BIN = (
    os.environ.get("CODE_GRAPH_BIN")
    or str(CODE_GRAPH_REPO_PATH / ".venv" / "bin" / "code-review-graph")
)


INSTRUCTIONS = """\
You are an expert code reviewer with access to a pre-built code graph
of the project being reviewed.

When the user gives you a GitHub pull-request URL:
1. Call `fetch_pr_context` to get the PR title, body, comments, and diff.
2. Use the code-graph tools to understand the change in context:
   - `get_minimal_context_tool` for a cheap orientation,
   - `detect_changes_tool` to see risk-scored impact,
   - `get_review_context_tool` for the token-optimised review bundle,
   - `query_graph_tool` / `traverse_graph_tool` for specific callers,
     callees, or tests.
3. Do not speculate about code you have not inspected via the graph.
4. Write a focused review.

Output format (markdown):

## Summary
<one or two sentences>

## Findings

### <Severity> — <Short title>
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Severities: Critical, High, Medium, Low. Be concise. Skip nits.
"""


def fetch_pr_context(pr_url: str) -> str:
    """Return the title, body, comments, and diff for a GitHub PR.

    Args:
        pr_url: A full GitHub pull-request URL, e.g.
            https://github.com/owner/repo/pull/123.

    Returns:
        A markdown string with sections for PR metadata and the diff.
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
    if not CODE_GRAPH_REPO_PATH.exists():
        raise SystemExit(
            "CODE_GRAPH_REPO_PATH (or REVIEWED_REPO_PATH) does not exist: "
            f"{CODE_GRAPH_REPO_PATH}"
        )
    if not Path(CODE_GRAPH_BIN).exists():
        raise SystemExit(
            f"code-review-graph binary not found at {CODE_GRAPH_BIN}. "
            "Install via `pip install code-review-graph` or set CODE_GRAPH_BIN."
        )

    server_params = StdioServerParameters(
        command=CODE_GRAPH_BIN,
        args=["serve"],
        cwd=str(CODE_GRAPH_REPO_PATH),
    )
    async with MCPTools(server_params=server_params, timeout_seconds=30) as graph:
        agent = Agent(
            model=Claude(id="claude-sonnet-4-6"),
            instructions=INSTRUCTIONS,
            tools=[fetch_pr_context, graph],
            markdown=True,
        )
        response = await agent.arun(f"Review this pull request: {pr_url}")
        return getattr(response, "content", None) or str(response)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python part2.py <github-pr-url>", file=sys.stderr)
        return 2
    print(asyncio.run(review(sys.argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
