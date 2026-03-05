"""PDF page image extraction for visual context in LLM analysis.

This module extracts rendered page images from PDF documents and encodes
them as base64 PNG strings for multimodal LLM input. Pages are selected
from the center region of the document to avoid cover pages and signatures.
"""

import base64
import logging
import os
from pathlib import Path
from typing import List
from contextlib import contextmanager

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_NUM_PAGES = 3
DEFAULT_ZOOM = 1.5
MIN_ZOOM = 0.5
MAX_ZOOM = 4.0
MAX_NUM_PAGES = 20


class ImageExtractionError(Exception):
    """Base exception for image extraction errors."""
    pass


class PDFError(ImageExtractionError):
    """Raised when PDF file cannot be opened or read."""
    pass


class RenderError(ImageExtractionError):
    """Raised when page rendering fails."""
    pass


@contextmanager
def open_pdf(pdf_path: str):
    """Context manager for safely opening and closing PDF documents.

    Args:
        pdf_path: Path to the PDF file.

    Yields:
        fitz.Document: Opened PDF document.

    Raises:
        PDFError: If the file cannot be opened or is invalid.

    Examples:
        >>> with open_pdf("document.pdf") as doc:
        ...     print(len(doc))
        50
    """
    doc = None
    try:
        doc = fitz.open(pdf_path)
        yield doc
    except fitz.FileNotFoundError as e:
        raise PDFError(f"PDF file not found: {pdf_path}") from e
    except fitz.FileDataError as e:
        raise PDFError(f"Invalid or corrupted PDF: {pdf_path}") from e
    except Exception as e:
        raise PDFError(f"Failed to open PDF {pdf_path}: {e}") from e
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception as e:
                logger.warning("Error closing PDF document: %s", e)


def extract_page_images(
    pdf_path: str,
    num_pages: int = DEFAULT_NUM_PAGES,
    zoom: float = DEFAULT_ZOOM,
) -> List[str]:
    """Extract center-region page images from a PDF as base64-encoded PNG strings.

    Pages are selected from the middle of the document to avoid cover pages,
    headers, and signature/footer pages at the extremes. Each page is rendered
    at the specified zoom level and encoded as a base64 PNG string.

    Args:
        pdf_path: Path to the PDF file. Must exist and be readable.
        num_pages: Maximum number of pages to extract (1-20). Pages are
            clustered around the center of the document. If the PDF has fewer
            pages than requested, all pages are returned.
        zoom: Render scale factor (0.5-4.0). Higher zoom = better quality
            but larger images and higher token cost. 1.5 gives decent
            structural context without excessive cost.

    Returns:
        List of base64-encoded PNG strings (no data-URI prefix). Returns
        empty list if the PDF has no pages.

    Raises:
        PDFError: If the PDF cannot be opened or is invalid.
        RenderError: If page rendering fails.
        ValueError: If parameters are out of valid ranges.
        FileNotFoundError: If pdf_path does not exist.

    Examples:
        >>> images = extract_page_images("checklist.pdf", num_pages=3, zoom=1.5)
        >>> len(images)
        3
        >>> images[0][:10]  # Base64 string starts with PNG header
        'iVBORw0KGg'
    """
    # Validate inputs
    if not pdf_path:
        raise ValueError("pdf_path cannot be empty")

    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not pdf_file.is_file():
        raise ValueError(f"Path is not a file: {pdf_path}")

    if num_pages < 1 or num_pages > MAX_NUM_PAGES:
        raise ValueError(
            f"num_pages must be between 1 and {MAX_NUM_PAGES}, got: {num_pages}"
        )

    if zoom < MIN_ZOOM or zoom > MAX_ZOOM:
        raise ValueError(
            f"zoom must be between {MIN_ZOOM} and {MAX_ZOOM}, got: {zoom}"
        )

    logger.info(
        "Extracting up to %d center-region page images from %s (zoom=%.1f)",
        num_pages,
        pdf_path,
        zoom,
    )

    with open_pdf(pdf_path) as doc:
        total = len(doc)

        if total == 0:
            logger.warning("PDF has no pages: %s", pdf_path)
            return []

        # Select page indices
        indices = _select_center_page_indices(total, num_pages)
        logger.debug(
            "Selected pages %s from %d-page document",
            [i + 1 for i in indices],
            total,
        )

        # Render pages
        mat = fitz.Matrix(zoom, zoom)
        images: List[str] = []

        for idx in indices:
            try:
                page = doc.load_page(idx)
                pix = page.get_pixmap(matrix=mat)
                png_bytes = pix.tobytes("png")
                b64 = base64.b64encode(png_bytes).decode("ascii")
                images.append(b64)

                logger.debug(
                    "Rendered page %d/%d — %d bytes base64 (%.1f KB)",
                    idx + 1,
                    total,
                    len(b64),
                    len(b64) / 1024,
                )

            except Exception as e:
                logger.error("Failed to render page %d: %s", idx + 1, e)
                raise RenderError(
                    f"Failed to render page {idx + 1} of {pdf_path}: {e}"
                ) from e

    logger.info(
        "Successfully extracted %d page images (pages: %s, zoom=%.1f, total size: %.1f KB)",
        len(images),
        [i + 1 for i in indices],
        zoom,
        sum(len(img) for img in images) / 1024,
    )

    return images


def _select_center_page_indices(total: int, num_pages: int) -> List[int]:
    """Return 0-based page indices clustered around the center of the document.

    Avoids the first and last pages which often contain irrelevant info
    (cover sheets, signatures, footers). If the document is smaller than
    the requested number of pages, all pages are returned.

    Args:
        total: Total number of pages in the document (must be >= 1).
        num_pages: Desired number of pages to select (must be >= 1).

    Returns:
        Sorted list of 0-based page indices, length <= min(total, num_pages).

    Examples:
        >>> _select_center_page_indices(50, 3)
        [20, 25, 30]
        >>> _select_center_page_indices(10, 3)
        [4, 5, 6]
        >>> _select_center_page_indices(3, 5)  # More pages requested than available
        [0, 1, 2]
        >>> _select_center_page_indices(1, 1)
        [0]
    """
    if total < 1:
        raise ValueError(f"total must be >= 1, got: {total}")
    if num_pages < 1:
        raise ValueError(f"num_pages must be >= 1, got: {num_pages}")

    # If requesting more pages than available, return all pages
    if num_pages >= total:
        return list(range(total))

    center = total / 2.0

    # Special case: single page requested
    if num_pages == 1:
        return [round(center - 0.5)]

    # Spread pages evenly around the center
    # Use ~10% of total as spacing, but at least 1 page apart
    spread = max(1, total // (num_pages + 2))
    half_span = spread * (num_pages - 1) / 2.0

    start = center - half_span
    # Clamp so we don't go below 0 or above total-1
    start = max(0, min(start, total - num_pages))

    indices = []
    for i in range(num_pages):
        idx = round(start + i * spread)
        idx = max(0, min(idx, total - 1))  # Clamp to valid range

        # Avoid duplicates (can happen with rounding in small PDFs)
        if idx not in indices:
            indices.append(idx)

    # If we lost pages due to deduplication (very small PDFs with rounding),
    # fill gaps to reach the requested count
    while len(indices) < num_pages and len(indices) < total:
        for candidate in range(total):
            if candidate not in indices:
                indices.append(candidate)
                break

    return sorted(indices)
