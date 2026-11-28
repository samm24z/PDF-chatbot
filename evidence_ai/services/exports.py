from importlib import import_module
import re
import textwrap

from evidence_ai.errors import ComponentUnavailableError


def markdown_with_citations(answer: str, citations: list[dict]) -> str:
    citation_by_id = {citation["source_id"]: citation for citation in citations}

    def replace_marker(match: re.Match[str]) -> str:
        citation = citation_by_id.get(f"S{match.group(1)}")
        if citation is None:
            return ""
        page = citation.get("page_start") or citation.get("page_number")
        title = citation.get("document_title") or citation["filename"]
        return f"[{title}, Page {page}]"

    rendered = re.sub(r"\[S(\d+)\]", replace_marker, answer)
    if citations:
        source_lines = [
            f"- {citation.get('document_title') or citation['filename']}, "
            f"page {citation.get('page_start') or citation['page_number']}: "
            f"{citation['excerpt']}"
            for citation in citations
        ]
        rendered += "\n\n### Sources\n\n" + "\n".join(source_lines)
    return rendered


def markdown_to_pdf(markdown: str) -> bytes:
    try:
        pymupdf = import_module("pymupdf")
    except ImportError as exc:
        raise ComponentUnavailableError(
            "PDF export requires the PyMuPDF package."
        ) from exc

    document = pymupdf.open()
    page = document.new_page()
    y = 52
    for raw_line in markdown.splitlines():
        line = re.sub(r"[*_`#]", "", raw_line).strip()
        if not line:
            y += 10
            continue
        font_size = 14 if raw_line.startswith("#") else 10.5
        for wrapped in textwrap.wrap(line, width=92) or [""]:
            rect = pymupdf.Rect(48, y, 548, 790)
            remaining = page.insert_textbox(
                rect,
                wrapped,
                fontname="helv",
                fontsize=font_size,
                lineheight=1.25,
            )
            if remaining < 0:
                page = document.new_page()
                y = 52
                rect = pymupdf.Rect(48, y, 548, 790)
                remaining = page.insert_textbox(
                    rect,
                    wrapped,
                    fontname="helv",
                    fontsize=font_size,
                    lineheight=1.25,
                )
                if remaining < 0:
                    raise ValueError("A line in the brief could not fit on a PDF page.")
            y += rect.height - remaining + 8
            if y > 770:
                page = document.new_page()
                y = 52

    try:
        return document.tobytes()
    finally:
        document.close()
