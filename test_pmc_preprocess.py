"""Five unit tests for the PMC data cleaning functions.

Save beside pmc_preprocess.py. Run with python -m unittest -v test_pmc_preprocess
or use Run Python File in VS Code. Only the Python standard library is needed.

AI assistance: OpenAI ChatGPT adapted the five tests from pmc_preprocess.py.
The XML examples are synthetic. These tests do not connect to PostgreSQL.
"""

import hashlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from pmc_preprocess import clean, read_article, transform


class PreprocessTests(unittest.TestCase):
    """Each test calls the actual project code with a small, known input."""

    def test_blanks_and_repeated_whitespace(self):
        # Once the extra spaces are removed, the last two paragraphs match.
        article = ET.fromstring("""
            <article>
                <body>
                    <p>  </p>
                    <p>A B</p>
                    <p>A   B</p>
                </body>
            </article>
        """)

        rows, counts = transform(article)

        self.assertEqual(rows, [("Body", "A B")])
        self.assertEqual(counts, {"candidates": 3, "empty": 1, "duplicates": 1})

    def test_distinct_sections_and_exclusions(self):
        # The same text can be meaningful in two different sections.
        article = ET.fromstring("""
            <article>
                <front>
                    <article-meta><abstract><p>A</p></abstract></article-meta>
                </front>
                <body>
                    <sec>
                        <title>Results</title>
                        <p>A</p>
                        <fig><caption><p>Figure caption</p></caption></fig>
                    </sec>
                </body>
                <back><p>Back matter</p></back>
            </article>
        """)

        rows, counts = transform(article)

        self.assertEqual(rows, [("Abstract", "A"), ("Results", "A")])
        self.assertEqual(counts["duplicates"], 0)

    def test_inline_text(self):
        # Keep the number inside the italic tag and the units after it.
        paragraph = ET.fromstring("<p>  Speed\n was <italic>0.04</italic>   m/s. </p>")

        self.assertEqual(clean(paragraph), "Speed was 0.04 m/s.")

    def test_no_loss_of_symbols(self):
        # XML encodes the less-than sign as &lt; in the input.
        paragraph = ET.fromstring("<p>n ≥ 25, p &lt; 0.05</p>")

        self.assertEqual(clean(paragraph), "n ≥ 25, p < 0.05")

    def test_wrong_checksum(self):
        # Use a temporary article so the real research files stay untouched.
        original = (
            b'<article><front><article-meta>'
            b'<article-id pub-id-type="pmc">1</article-id>'
            b'<title-group><article-title>Sample</article-title></title-group>'
            b'</article-meta></front><body><p>Original text</p></body></article>'
        )
        reference = {
            "pmcid": "PMC1",
            "local_xml": "PMC1.nxml",
            "title": "Sample",
            "sha256": hashlib.sha256(original).hexdigest(),
        }

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            article_file = folder / reference["local_xml"]
            article_file.write_bytes(original)

            # First verify that the original file is accepted.
            _, title = read_article(folder, reference)
            self.assertEqual(title, "Sample")

            # Changing only the body leaves valid XML but invalidates its checksum.
            article_file.write_bytes(original.replace(b"Original", b"Changed"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_article(folder, reference)


if __name__ == "__main__":
    unittest.main(verbosity=2)
