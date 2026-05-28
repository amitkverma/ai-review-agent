"""Part 1 — Agno agent + a gh-CLI tool that fetches PR context.

Give it a GitHub pull-request URL; the agent calls the tool to fetch the
diff and PR metadata, then writes a code review.
"""
from __future__ import annotations

import subprocess
import sys

from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.anthropic import Claude

load_dotenv()


INSTRUCTIONS = """\
You are an expert code reviewer.

When the user gives you a GitHub pull-request URL, call the
`fetch_pr_context` tool with that URL to get the PR's title, body,
review comments, and diff. Then write a focused review.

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
        A markdown string with sections for PR metadata and the diff,
        ready to feed into a code reviewer.
    """
    meta = subprocess.run(
        ["gh", "pr", "view", pr_url, "--json", "title,body,comments"],
        capture_output=True, text=True, check=True,
    ).stdout
    diff = subprocess.run(
        ["gh", "pr", "diff", pr_url],
        capture_output=True, text=True, check=True,
    ).stdout
    return f"## PR metadata (JSON)\n\n{meta}\n## Diff\n\n```diff\n{diff}\n```\n"


agent = Agent(
    model=Claude(id="claude-sonnet-4-6"),
    instructions=INSTRUCTIONS,
    tools=[fetch_pr_context],
    markdown=True,
)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python part1.py <github-pr-url>", file=sys.stderr)
        return 2
    pr_url = sys.argv[1]
    response = agent.run(f"Review this pull request: {pr_url}")
    print(getattr(response, "content", None) or response)
    return 0


if __name__ == "__main__":
    sys.exit(main())
