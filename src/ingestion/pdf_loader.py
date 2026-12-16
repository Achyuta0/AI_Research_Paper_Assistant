from pathlib import Path
from typing import Any
import pymupdf

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}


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

def load_document(path: str | Path) -> list[dict[str, Any]]:
    """Loads a supported document (.pdf, .txt, .md) into page dicts."""
    file_path = Path(path)
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)
    if ext in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8")
        return [{"source": file_path.name, "page": 1, "text": text}]

    raise ValueError(f"Unsupported file type: {ext}")


if __name__ == "__main__":
    sample_pdf = Path("src/ingestion/docs/129466.pdf")
    extracted = load_pdf(sample_pdf)
    print(f"Extracted {len(extracted)} pages from {sample_pdf.name}")
    if extracted:
        print(extracted[0])