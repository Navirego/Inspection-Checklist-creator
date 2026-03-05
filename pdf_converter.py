import os
import logging

from markitdown import MarkItDown
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def convert_pdf_to_markdown(pdf_path: str) -> str:
    """Convert a PDF to markdown using MarkItDown backed by Azure Document Intelligence.

    Requires AZURE_DI_ENDPOINT and AZURE_DI_KEY in environment.

    Note: If your markitdown version uses different parameter names,
    check the docs — older versions may use `docintel_endpoint`/`docintel_key`,
    newer versions may accept a pre-built DocumentIntelligenceClient via `docintel_client`.
    """
    endpoint = os.getenv("AZURE_DI_ENDPOINT")
    key = os.getenv("AZURE_DI_KEY")

    if not endpoint or not key:
        raise ValueError(
            "AZURE_DI_ENDPOINT and AZURE_DI_KEY must be set in .env"
        )

    logger.info("Converting PDF: %s", pdf_path)

    md = MarkItDown(docintel_endpoint=endpoint, docintel_key=key)
    result = md.convert(pdf_path)
    text = result.text_content

    logger.info("Conversion complete — %d characters", len(text))
    return text
