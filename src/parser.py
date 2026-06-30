"""Universal document and image parsing helpers."""

from pathlib import Path


def parse_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def parse_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def parse_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_image_text(path: Path) -> str:
    """Run OCR on an image file and return extracted text.

    This uses `pytesseract` when available. If OCR dependencies are missing,
    the function degrades gracefully and returns an empty string.
    """
    try:
        from PIL import Image
        import pytesseract
    except Exception:
        return ""

    try:
        image = Image.open(path).convert("RGB")
        text = pytesseract.image_to_string(image, lang="eng+chi_sim")
        return text.strip()
    except Exception:
        return ""


PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".md": parse_markdown,
    ".txt": parse_txt,
}


def parse_file(path: Path | str) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    parser = PARSERS.get(ext)
    if not parser:
        raise ValueError(f"Unsupported file type: {ext}")
    return parser(path)
