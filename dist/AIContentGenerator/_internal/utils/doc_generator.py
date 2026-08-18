from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from io import BytesIO
import requests
from PIL import Image
import re


# XML 1.0 only allows these code points; stray control characters that
# some LLMs occasionally emit make the .docx invalid, which is exactly
# what causes Word to "repair" the file and show it blank.
_INVALID_XML_RE = re.compile(
    '[^\u0009\u000A\u000D\u0020-\uD7FF\uE000-\uFFFD\U00010000-\U0010FFFF]'
)


def sanitize_text(text):
    """Remove characters that are not valid in XML 1.0 (prevents corrupt .docx)."""
    if not text:
        return ""
    return _INVALID_XML_RE.sub('', text)


class WordDocumentGenerator:
    def __init__(self):
        self.doc = Document()
        self.setup_styles()

    def setup_styles(self):
        h1_style = self.doc.styles.add_style('CustomH1', WD_STYLE_TYPE.PARAGRAPH)
        h1_style.font.size = Pt(28)
        h1_style.font.bold = True
        h1_style.font.color.rgb = RGBColor(26, 26, 46)
        h1_style.paragraph_format.space_after = Pt(24)
        h1_style.paragraph_format.space_before = Pt(18)
        h1_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

        h2_style = self.doc.styles.add_style('CustomH2', WD_STYLE_TYPE.PARAGRAPH)
        h2_style.font.size = Pt(18)
        h2_style.font.bold = True
        h2_style.font.color.rgb = RGBColor(74, 111, 165)
        h2_style.paragraph_format.space_after = Pt(12)
        h2_style.paragraph_format.space_before = Pt(18)

        h3_style = self.doc.styles.add_style('CustomH3', WD_STYLE_TYPE.PARAGRAPH)
        h3_style.font.size = Pt(14)
        h3_style.font.bold = True
        h3_style.font.color.rgb = RGBColor(90, 90, 90)
        h3_style.paragraph_format.space_after = Pt(8)
        h3_style.paragraph_format.space_before = Pt(12)

        body_style = self.doc.styles.add_style('CustomBody', WD_STYLE_TYPE.PARAGRAPH)
        body_style.font.size = Pt(12)
        body_style.font.name = 'Calibri'
        body_style.paragraph_format.space_after = Pt(12)
        body_style.paragraph_format.line_spacing = 1.5

        caption_style = self.doc.styles.add_style('CustomCaption', WD_STYLE_TYPE.PARAGRAPH)
        caption_style.font.size = Pt(10)
        caption_style.font.italic = True
        caption_style.font.color.rgb = RGBColor(100, 100, 100)
        caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption_style.paragraph_format.space_after = Pt(16)


def add_formatted_paragraph(doc, text, style='CustomBody'):
    """Add a paragraph, converting **bold** markdown into real bold runs.
    All text is sanitized first to guarantee valid XML."""
    text = sanitize_text(text)
    para = doc.add_paragraph(style=style)
    parts = re.split(r'(\*\*.*?\*\*)', text)
    for part in parts:
        if not part:
            continue
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            run = para.add_run(part[2:-2])
            run.bold = True
        else:
            para.add_run(part)
    return para


def clean_line(line):
    """Strip leading markdown structural markers (#, ##, H2:, etc.)"""
    line = re.sub(r'^#{1,6}\s*', '', line)
    line = re.sub(r'^H[123]:?\s*-?\s*', '', line, flags=re.IGNORECASE)
    return line.strip()


def _embed_image(doc, img_url, caption_text):
    """Download + embed one image with a caption paragraph underneath.
    Returns True on success, False if the image was skipped."""
    try:
        response = requests.get(img_url, timeout=10)
        if response.status_code != 200:
            return False

        raw_bytes = response.content

        # Validate without consuming the stream we'll actually embed
        check_stream = BytesIO(raw_bytes)
        with Image.open(check_stream) as im:
            im.load()

        embed_stream = BytesIO(raw_bytes)
        doc.add_picture(embed_stream, width=Inches(6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

        add_formatted_paragraph(doc, caption_text, style='CustomCaption')
        return True
    except Exception as img_err:
        print(f"⚠️ Skipped image (invalid/corrupt): {img_err}")
        return False


def create_word_doc(title, content, images=None, h2_headings=None):
    """
    Create a Word document with:
    - Bold centered H1 title
    - Content parsed into H2 / H3 headings and body paragraphs, with
      inline **bold** markdown converted to real bold text
    - Images placed right under the H2 heading they belong to, each with
      a numbered "Figure N: description" caption
    - All text sanitized for valid XML (prevents "needs repair" / blank doc)

    images accepts two formats:
      - dict:  {heading_text: {"url": ..., "alt": ...}}  <- from
               search_images_for_headings(), placed inline under that heading
      - list:  [{"url": ..., "alt": ...}, ...]  <- legacy, placed at the top
    """
    h2_headings = h2_headings or []
    content = content or ""

    if isinstance(images, dict):
        heading_images = dict(images)   # heading -> {"url","alt"}, consumed as matched
        top_images = []
    else:
        heading_images = {}
        top_images = list(images or [])

    generator = WordDocumentGenerator()
    doc = generator.doc
    figure_num = 1

    # H1 Title
    add_formatted_paragraph(doc, title or "Untitled Article", style='CustomH1')

    # Legacy top-of-doc images (only used when a plain list was passed in)
    for img in top_images[:3]:
        img_url = img.get("url") if isinstance(img, dict) else img
        img_alt = (img.get("alt") or "").strip() if isinstance(img, dict) else ""
        if not img_url:
            continue
        caption = f"Figure {figure_num}" + (f": {img_alt}" if img_alt else "")
        if _embed_image(doc, img_url, caption):
            figure_num += 1

    if top_images or heading_images:
        doc.add_paragraph('_' * 50, style='CustomBody')

    h2_lookup = [h2.strip().lower() for h2 in h2_headings if h2.strip()]

    def _find_heading_image(line_text):
        """Match a content line against remaining heading_images keys (case-insensitive)."""
        line_lower = line_text.lower()
        for key in list(heading_images.keys()):
            if key.lower() in line_lower or line_lower in key.lower():
                return key
        return None

    lines = content.split('\n')
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        is_heading = False
        heading_style = None

        if line.startswith('### '):
            is_heading, heading_style = True, 'CustomH3'
        elif line.startswith('## ') or line.startswith('# '):
            is_heading, heading_style = True, 'CustomH2'
        elif re.fullmatch(r'\*\*.+\*\*', line) and len(line) < 100:
            is_heading, heading_style = True, 'CustomH2'
        elif any(h2 and h2 in line.lower() for h2 in h2_lookup) and len(line) < 100:
            is_heading, heading_style = True, 'CustomH2'
        elif len(line) < 60 and line.isupper() and not line.endswith(('.', '?', '!')):
            is_heading, heading_style = True, 'CustomH2'

        if is_heading:
            clean_text = clean_line(line.strip('*'))
            add_formatted_paragraph(doc, clean_text, style=heading_style)

            if heading_style == 'CustomH2':
                matched_key = _find_heading_image(clean_text)
                if matched_key:
                    img = heading_images.pop(matched_key)
                    caption = f"Figure {figure_num}" + (f": {img.get('alt')}" if img.get('alt') else "")
                    if _embed_image(doc, img.get("url"), caption):
                        figure_num += 1
            continue

        add_formatted_paragraph(doc, clean_line(line), style='CustomBody')

    # Any heading images that never matched a line in the body (heading text
    # phrased differently by the AI model) - still include them at the end
    # rather than silently dropping them.
    if heading_images:
        add_formatted_paragraph(doc, "Additional Images", style='CustomH2')
        for heading_key, img in heading_images.items():
            caption = f"Figure {figure_num}: {heading_key}"
            if img.get("alt"):
                caption += f" — {img['alt']}"
            if _embed_image(doc, img.get("url"), caption):
                figure_num += 1

    return doc


def save_doc_bytes(doc):
    """Save a python-docx Document object to a BytesIO buffer ready for download."""
    doc_bytes = BytesIO()
    doc.save(doc_bytes)
    doc_bytes.seek(0)
    return doc_bytes