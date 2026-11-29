"""The report assembler: sections are pulled by heading, and anything missing becomes a TODO."""
from scripts.build_report import build_markdown, extract_section, shift_headings

SOURCE = """# Member file

## 1. First part
Intro text.

### 1.1 Detail
Detail text.

## 2. Second part
Other text.
"""


def test_extract_section_stops_at_next_peer_heading_and_ignores_numbering():
    level, body = extract_section(SOURCE, "First part")
    assert level == 2
    assert "Detail text." in body and "Other text." not in body
    assert extract_section(SOURCE, "Missing") is None


def test_shift_headings_drops_numbering():
    assert shift_headings("### 1.1 Detail", -1) == "## Detail"


def test_outline_pulls_sections_and_marks_missing_ones(tmp_path):
    (tmp_path / "member.md").write_text(SOURCE, encoding="utf-8")
    outline = {"title": "T", "chapters": [
        {"title": "Chapter", "items": [
            {"from": "member.md", "section": "First part"},
            {"from": "absent.md", "section": "X", "owner": "Om"},
            {"todo": "write G3", "owner": "Taneesh"},
        ]},
    ]}
    report = build_markdown(outline, tmp_path, root=tmp_path)
    text = "\n".join(report.parts)
    assert "## Chapter" in text and "Intro text." in text
    assert "\n### Detail" in text and "#### Detail" not in text  # child sits one level below the chapter
    assert "First part" not in text  # the section's own heading is replaced by the chapter heading
    assert report.todos == ["section 'X' from absent.md (Om)", "write G3 (Taneesh)"]
