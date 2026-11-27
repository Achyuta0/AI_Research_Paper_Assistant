from pathlib import Path
from typing import Any
import pymupdf


def load_pdf(path: str | Path) -> list[dict[str, Any]]:
    """Extracts text page-by-page from a PDF with source and 1-indexed page metadata."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[dict[str, Any]] = []
    # Context manager guarantees the C-level MuPDF document closes even if an error occurs
    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": page.get_text(),
                }
            )
    return pages


if __name__ == "__main__":
    sample_pdf = Path("src/ingestion/docs/129466.pdf")
    extracted = load_pdf(sample_pdf)
    print(f"Extracted {len(extracted)} pages from {sample_pdf.name}")
    if extracted:
        print(extracted[0])