"""
utils/pdf_parser.py
Extract raw text from clinical protocol PDF files.
"""

import logging
from pathlib import Path
import pdfplumber

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract all text from a PDF file.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Full text content as a single string
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- Page {i+1} ---\n{text}")

    full_text = "\n\n".join(pages_text)
    logger.info(f"Extracted {len(full_text)} characters from {pdf_path.name}")
    return full_text


def extract_text_from_string(content: bytes) -> str:
    """
    Extract text from PDF bytes (for Streamlit file uploader).

    Args:
        content: PDF file as bytes

    Returns:
        Extracted text
    """
    import io
    pages_text = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages_text.append(f"--- Page {i+1} ---\n{text}")
    return "\n\n".join(pages_text)


def chunk_text(text: str, max_chars: int = 12000) -> list[str]:
    """
    Split long text into chunks for Bedrock context window.

    Args:
        text: Full document text
        max_chars: Max characters per chunk

    Returns:
        List of text chunks
    """
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current = ""

    for para in paragraphs:
        if len(current) + len(para) > max_chars:
            if current:
                chunks.append(current.strip())
            current = para
        else:
            current += "\n\n" + para

    if current:
        chunks.append(current.strip())

    logger.info(f"Split document into {len(chunks)} chunks")
    return chunks
