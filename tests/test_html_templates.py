import unittest

from htmlTemplates import bot_template, render_message


class RenderMessageTests(unittest.TestCase):
    def test_escapes_html_in_message_content(self):
        rendered = render_message(bot_template, '<script>alert("x")</script>')

        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("&quot;x&quot;", rendered)

    def test_preserves_template_and_plain_message(self):
        rendered = render_message(bot_template, "Answer & explanation")

        self.assertIn("EVIDENCE AI", rendered)
        self.assertIn("Answer &amp; explanation", rendered)
        self.assertNotIn("{{MSG}}", rendered)


if __name__ == "__main__":
    unittest.main()
