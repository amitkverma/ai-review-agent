"""Part 5 — Hybrid format & filter stage on top of Part 4's team.

Adds a two-step post-processing pipeline to Part 4:

  1. Deterministic (Python): parse findings from the team's markdown,
     dedupe by normalised title, drop pure duplicates, cap to top 8
     by severity weight.
  2. LLM editor agent: rewrite the capped list as a polished review —
     a one-sentence executive summary plus the top 4-5 findings with
     final severity labels and a "drop reason" for anything trimmed.

This is what production review tools (CodeRabbit, Greptile, ...) do
under the hood: a noisy multi-agent stage followed by a deterministic
filter and an LLM polish.

Prereqs:
  - `code-review-graph build` has been run inside REVIEWED_REPO_PATH.
  - mock_jira_mcp.py lives next to this file.

Run:
    python part5.py <github-pr-url>
"""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from dataclasses import dataclass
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

SEVERITY_WEIGHTS = {"Critical": 5, "High": 3, "Medium": 2, "Low": 1}
TOP_K_AFTER_DETERMINISTIC = 8     # cap before LLM editor
TARGET_FINAL_COUNT = 5            # editor aims for ~5 findings


# ---------------------------------------------------------------------------
# Shared tool: PR fetcher (same as parts 1-4)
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
# Specialist + team prompts (same shape as Part 4)
# ---------------------------------------------------------------------------
PERF_SEC_INSTRUCTIONS = """\
You are the performance and security specialist on a code-review team.

Scope STRICTLY to security defects (injection, auth, secrets, BOLA/IDOR,
CSRF, SSRF, ...) and performance defects (N+1, blocking I/O, cache
invalidation, unbounded memory). Skip style and pure business logic.

Use `fetch_pr_context` for the diff and the code-graph tools for
context. Output findings as markdown:

### <Severity> — <Short title>
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Severities: Critical, High, Medium, Low. If nothing in scope, write
"No perf/security defects."
"""

STANDARDS_INSTRUCTIONS = """\
You are the coding-standards specialist on a code-review team.

Scope STRICTLY to: naming, dead code, duplication, type hints, error
handling style, logging style, test structure, and consistency with
existing patterns (use the code graph to learn the patterns). Skip
security, performance, and business logic.

Output the same markdown shape as the other specialists. If nothing
in scope, write "No standards defects."
"""

BUSINESS_INSTRUCTIONS = """\
You are the business-logic specialist on a code-review team.

REQUIRED workflow:
1. `fetch_pr_context`, then look for a ticket reference in title/body.
2. If none, call `list_tickets` and pick the best match by title.
3. Call `get_ticket` for the chosen ticket.
4. For EACH acceptance criterion, decide whether the diff satisfies it.
   Write a markdown table of verdicts.
5. List findings for violated criteria using the standard shape.

Skip pure security/performance bugs unless they're also spec violations.
"""

TEAM_INSTRUCTIONS = """\
You are the coordinator of a code-review team with three specialists
(perf-sec, standards, business). Delegate the PR to ALL three in one
round. After they reply, merge by deduping duplicates and present:

## Summary
<one sentence>

## Spec compliance
<the business agent's table>

## Findings
### <Severity> — <Short title>
- **Source:** perf-sec | standards | business (combine with `+` if multiple)
- **File:** path/to/file
- **Why it matters:** <impact>
- **Fix:** <concrete suggestion>

Order Critical → Low. Do NOT cap; the editor will filter later.
"""

EDITOR_INSTRUCTIONS = f"""\
You are the editor of a code review. Your input is a list of at most
{TOP_K_AFTER_DETERMINISTIC} findings already deduped and severity-sorted
by a deterministic filter.

Your job:
1. Read all findings.
2. Pick the TOP {TARGET_FINAL_COUNT} that a maintainer must act on before
   merging. Heuristic: a Critical security or spec violation always
   makes the cut; a Low style nit almost never does.
3. Re-rank severities if multi-source agreement (3 specialists) signals
   higher priority than a single specialist's call.
4. Write the final review.

Output format:

## Executive summary
<one sentence: ticket id (if any) + overall verdict + headline risk>

## Top findings
### 1. <Severity> — <Short title>
- **Source:** ...
- **File:** ...
- **Why it matters:** ...
- **Fix:** ...

(repeat for items 2..{TARGET_FINAL_COUNT})

## Trimmed
- <title of trimmed finding> — <one-line reason it was dropped>

Be concise. Do not invent findings; only re-order, re-rank, and drop.
"""


# ---------------------------------------------------------------------------
# Deterministic step: parse, dedupe, cap
# ---------------------------------------------------------------------------
@dataclass
class Finding:
    severity: str
    title: str
    body: str  # full markdown block including the heading

    @property
    def weight(self) -> int:
        return SEVERITY_WEIGHTS.get(self.severity, 0)


_HEADING_RE = re.compile(
    r"^###\s+(?:\S+\s+)?(Critical|High|Medium|Low)\s*[—–-]\s*(.+?)\s*$",
    re.MULTILINE,
)


def parse_findings(markdown: str) -> list[Finding]:
    """Extract findings from the team's markdown by splitting on `### `."""
    findings: list[Finding] = []
    matches = list(_HEADING_RE.finditer(markdown))
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        block = markdown[start:end].rstrip()
        findings.append(Finding(severity=m.group(1), title=m.group(2), body=block))
    return findings


def _normalise_title(t: str) -> str:
    """Lower, strip punctuation, collapse whitespace — for dedupe matching."""
    cleaned = re.sub(r"[^\w\s]", " ", t.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def dedupe_and_cap(findings: list[Finding], cap: int) -> list[Finding]:
    """Dedupe by normalised title (keep highest-severity copy), then
    sort by severity weight desc and cap to `cap`."""
    best_by_key: dict[str, Finding] = {}
    for f in findings:
        key = _normalise_title(f.title)
        existing = best_by_key.get(key)
        if existing is None or f.weight > existing.weight:
            best_by_key[key] = f
    deduped = sorted(best_by_key.values(), key=lambda x: -x.weight)
    return deduped[:cap]


# ---------------------------------------------------------------------------
# Async pipeline: team → deterministic filter → editor
# ---------------------------------------------------------------------------
async def review(pr_url: str) -> str:
    from agno.agent import Agent
    from agno.models.anthropic import Claude
    from agno.team import Team, TeamMode
    from agno.tools.mcp import MCPTools

    if not CODE_GRAPH_REPO_PATH.exists():
        raise SystemExit(f"REVIEWED_REPO_PATH does not exist: {CODE_GRAPH_REPO_PATH}")
    if not Path(CODE_GRAPH_BIN).exists():
        raise SystemExit(f"code-review-graph binary not found at {CODE_GRAPH_BIN}.")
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

        team_response = await team.arun(f"Review this pull request: {pr_url}")
        raw_review = getattr(team_response, "content", None) or str(team_response)

        # --- Deterministic filter --------------------------------------------
        all_findings = parse_findings(raw_review)
        filtered = dedupe_and_cap(all_findings, cap=TOP_K_AFTER_DETERMINISTIC)

        # Preserve the team's Summary + Spec compliance sections; they're
        # not findings and the editor needs them as context.
        prelude = raw_review.split("## Findings", 1)[0].rstrip()
        capped_review = (
            prelude
            + "\n\n## Findings (deterministic top "
            + str(len(filtered))
            + ")\n\n"
            + "\n\n".join(f.body for f in filtered)
            + "\n"
        )

        # --- LLM editor ------------------------------------------------------
        editor = Agent(
            name="editor",
            model=Claude(id=MODEL_ID),
            instructions=EDITOR_INSTRUCTIONS,
            markdown=True,
        )
        editor_response = await editor.arun(
            "Polish this PR review into the top findings:\n\n" + capped_review
        )
        final = getattr(editor_response, "content", None) or str(editor_response)

        meta = (
            f"\n\n---\n_Pipeline: 3 specialists → "
            f"{len(all_findings)} raw findings → "
            f"deterministic dedupe to {len(filtered)} → "
            f"editor to top {TARGET_FINAL_COUNT}._\n"
        )
        return final + meta


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python part5.py <github-pr-url>", file=sys.stderr)
        return 2
    print(asyncio.run(review(sys.argv[1])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
