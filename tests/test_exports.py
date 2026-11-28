import unittest

from evidence_ai.services.exports import markdown_with_citations


class ExportTests(unittest.TestCase):
    def test_brief_exports_replace_source_ids_with_persisted_citation_metadata(self):
        rendered = markdown_with_citations(
            "Revenue increased by 15 percent. [S1]",
            [
                {
                    "source_id": "S1",
                    "document_title": "Annual Report",
                    "filename": "annual-report.pdf",
                    "page_start": 8,
                    "page_number": 8,
                    "excerpt": "Revenue increased by 15 percent.",
                }
            ],
        )

        self.assertIn("[Annual Report, Page 8]", rendered)
        self.assertIn("Annual Report, page 8:", rendered)
        self.assertNotIn("[S1]", rendered)


if __name__ == "__main__":
    unittest.main()
