"""Part 4 — Three specialist agents in an Agno Team.

Builds on Part 3 by splitting the single reviewer into three focused
specialists, all sharing the same tools (gh PR context, code graph,
mock-Jira). A coordinator delegates the PR to all three in one round
and synthesises their findings.

Specialists:
  - perf_sec_agent   — performance + security
  - standards_agent  — coding standards + idioms + maintainability
  - business_agent   — business logic + spec adherence (PROD-101 etc.)

Prereqs:
  - `code-review-graph build` has been run inside REVIEWED_REPO_PATH.
  - mock_jira_mcp.py lives next to this file.

Run:
    python part4.py <github-pr-url>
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

MODEL_ID = "claude-sonnet-4-6"


# ---------------------------------------------------------------------------
# Shared tool: PR fetcher (same as parts 1-3)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Specialist prompts
# ---------------------------------------------------------------------------
PERF_SEC_INSTRUCTIONS = """\
You are the performance and security specialist on a code-review team.

Scope STRICTLY to:
- security defects (injection, auth, secrets, BOLA/IDOR, CSRF, SSRF, ...);
- performance defects (N+1 queries, hot-path allocations, blocking I/O,
  unbounded memory, cache invalidation bugs).

Skip style, formatting, naming, and pure business-logic concerns —
other specialists cover those.

Use `fetch_pr_context` for the diff. Use the code-graph tools
(detect_changes, query_graph, get_review_context) to find callers,
data flows, and untested risk areas. Use list_tickets / get_ticket
ONLY if needed to confirm whether a security concern is in-scope for
the change.

Output as markdown findings:

### <Severity> — <Short title>
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Severities: Critical, High, Medium, Low. Be concise. If no defects
in your scope, write a single line: "No perf/security defects."
"""

STANDARDS_INSTRUCTIONS = """\
You are the coding-standards specialist on a code-review team.

Scope STRICTLY to:
- code clarity, naming, dead code, duplication;
- type hints, error handling style, logging style;
- test coverage gaps (existence and structure of tests, not whether
  they enforce a business rule);
- consistency with the rest of the codebase (use the code graph to
  see existing patterns and conventions).

Skip security, performance, and business-logic concerns — other
specialists cover those.

Use `fetch_pr_context` and the code-graph tools to compare new code
against existing conventions.

Output the same markdown format as the other specialists. Severities:
Critical, High, Medium, Low. If no defects in your scope, write a
single line: "No standards defects."
"""

BUSINESS_INSTRUCTIONS = """\
You are the business-logic specialist on a code-review team.

Scope STRICTLY to:
- correctness against the product spec (read tickets via
  `list_tickets` / `get_ticket`);
- domain rules (authorization scope, money handling, idempotency,
  audit trail requirements that come from the spec);
- spec-compliance gaps.

Skip pure security or performance bugs unless they are also a spec
violation. Skip pure style.

REQUIRED workflow:
1. Call `fetch_pr_context`.
2. Find a ticket reference in the PR title/body. If missing, call
   `list_tickets` and pick the best match by title.
3. Call `get_ticket` to read the acceptance_criteria.
4. For EACH acceptance criterion, decide whether the diff satisfies
   it. List the verdicts as a small markdown table.
5. Then list any findings for criteria the diff violates.

Output a markdown section that starts with the ticket ID, then the
spec-compliance table, then findings in the same format the other
specialists use.
"""

TEAM_INSTRUCTIONS = """\
You are the coordinator of a code-review team with three specialists:
- the perf/security agent,
- the standards agent,
- the business-logic agent.

Workflow:
1. Delegate the PR to ALL three specialists in a single round.
2. Wait for their findings.
3. Merge: if two specialists report the same defect, keep the
   business agent's framing if it cites the spec; otherwise keep
   whichever framing is clearest. Deduplicate by (file, problem).
4. Present the final review in this exact structure:

## Summary
<one or two sentences referencing the ticket and overall verdict>

## Spec compliance
<the business agent's table, verbatim if useful>

## Findings (merged)
### <Severity> — <Short title>
- **Source:** perf-sec | standards | business (or "perf-sec + business" if both flagged it)
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Order findings by severity (Critical → Low). Cap at the top 8 across
all specialists; drop pure duplicates and pure style nits.
"""


async def review(pr_url: str) -> str:
    from agno.agent import Agent
    from agno.models.anthropic import Claude
    from agno.team import Team, TeamMode
    from agno.tools.mcp import MCPTools

    if not CODE_GRAPH_REPO_PATH.exists():
        raise SystemExit(
            "REVIEWED_REPO_PATH does not exist: " f"{CODE_GRAPH_REPO_PATH}"
        )
    if not Path(CODE_GRAPH_BIN).exists():
        raise SystemExit(
            f"code-review-graph binary not found at {CODE_GRAPH_BIN}."
        )
    if not MOCK_JIRA_SCRIPT.exists():
        raise SystemExit(f"mock_jira_mcp.py not found at {MOCK_JIRA_SCRIPT}")

    crg = StdioServerParameters(
        command=CODE_GRAPH_BIN, args=["serve"], cwd=str(CODE_GRAPH_REPO_PATH),
    )
    jira = StdioServerParameters(
        command=sys.executable, args=[str(MOCK_JIRA_SCRIPT)],
    )
    async with MCPTools(server_params=crg, timeout_seconds=30) as graph, \
               MCPTools(server_params=jira, timeout_seconds=30) as tickets:
        shared_tools = [fetch_pr_context, graph, tickets]

        perf_sec_agent = Agent(
            name="perf-sec",
            role="Performance and security specialist",
            model=Claude(id=MODEL_ID),
            instructions=PERF_SEC_INSTRUCTIONS,
            tools=shared_tools,
            markdown=True,
        )
        standards_agent = Agent(
            name="standards",
            role="Coding standards specialist",
            model=Claude(id=MODEL_ID),
            instructions=STANDARDS_INSTRUCTIONS,
            tools=shared_tools,
            markdown=True,
        )
        business_agent = Agent(
            name="business",
            role="Business-logic and spec-compliance specialist",
            model=Claude(id=MODEL_ID),
            instructions=BUSINESS_INSTRUCTIONS,
            tools=shared_tools,
            markdown=True,
        )

        team = Team(
            members=[perf_sec_agent, standards_agent, business_agent],
            model=Claude(id=MODEL_ID),
            mode=TeamMode.coordinate,
            delegate_to_all_members=True,
            instructions=TEAM_INSTRUCTIONS,
            markdown=True,
        )

        response = await team.arun(f"Review this pull request: {pr_url}")
        return getattr(response, "content", None) or str(response)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python part4.py <github-pr-url>", file=sys.stderr)
        return 2
    print(asyncio.run(review(sys.argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
