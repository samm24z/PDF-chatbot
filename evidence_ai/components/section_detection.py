import re


class SectionDetector:
    _heading = re.compile(
        r"^\s*(?:(?:\d+(?:\.\d+)*[.)]?)\s+)?"
        r"(?:[A-Z][A-Z0-9\s&,:/\-]{2,}|[A-Z][A-Za-z0-9\s&,:/\-]{2,})\s*$"
    )

    def detect(self, text: str) -> list[tuple[int, str]]:
        headings = []
        offset = 0
        for line in text.splitlines(keepends=True):
            candidate = line.strip()
            if candidate and len(candidate) <= 100 and self._heading.fullmatch(candidate):
                if len(candidate.split()) <= 12 and not candidate.endswith((".", ";")):
                    headings.append((offset, candidate))
            offset += len(line)
        return headings

    @staticmethod
    def section_at(offset: int, headings: list[tuple[int, str]]) -> str | None:
        section = None
        for heading_offset, heading in headings:
            if heading_offset > offset:
                break
            section = heading
        return section

