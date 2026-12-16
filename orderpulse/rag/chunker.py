"""Clause-aware Markdown parser for Zomato SOP policy documents."""

import re
from pathlib import Path
from orderpulse.core.protocols import PolicyChunk

CLAUSE_HEADER_RE = re.compile(r"^##\s+([A-Z]+-\d+\.\d+)\s+(.+)$")
CREDIT_RE = re.compile(r"max_credit_inr:\s*(\d+)")

def parse_policy_directory(policies_dir: Path) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8")
        blocks = re.split(r"(?=^##\s+)", raw.strip(), flags=re.MULTILINE)
        for blk in blocks:
            lines = [ln.strip() for ln in blk.strip().splitlines() if ln.strip()]
            if not lines:
                continue
            m_hdr = CLAUSE_HEADER_RE.match(lines[0])
            if not m_hdr:
                continue
            clause_id = m_hdr.group(1)
            section = m_hdr.group(2).strip()
            max_credit = 0
            body_lines: list[str] = []
            for ln in lines[1:]:
                m_cr = CREDIT_RE.search(ln)
                if m_cr:
                    max_credit = int(m_cr.group(1))
                else:
                    body_lines.append(ln)
            chunks.append(
                PolicyChunk(
                    clause_id=clause_id,
                    section=section,
                    text=" ".join(body_lines),
                    max_credit_inr=max_credit,
                    score=0.0,
                )
            )
    return chunks
