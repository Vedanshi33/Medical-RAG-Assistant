from __future__ import annotations

import io

import pdfplumber


def process_document(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    name = uploaded_file.name.lower()

    if uploaded_file.type == "application/pdf" or name.endswith(".pdf"):
        return _extract_pdf_text(uploaded_file)

    if uploaded_file.type == "text/plain" or name.endswith(".txt"):
        raw = uploaded_file.read()
        return raw.decode("utf-8", errors="replace")

    raise ValueError(
        f"Unsupported file type '{uploaded_file.type}'. Please upload a PDF or TXT file."
    )


def _extract_pdf_text(uploaded_file) -> str:
    """Extract text and tables from every page of a PDF."""
    text_parts: list[str] = []
    pdf_bytes = io.BytesIO(uploaded_file.read())

    with pdfplumber.open(pdf_bytes) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {page_num} ---\n{page_text}")

            # Represent structured tables as pipe-separated rows
            for table in page.extract_tables():
                for row in table:
                    cells = [cell.strip() if cell else "" for cell in row]
                    row_str = " | ".join(cells)
                    if row_str.strip(" |"):
                        text_parts.append(row_str)

    return "\n\n".join(text_parts)
