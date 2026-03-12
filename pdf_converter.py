import os
import logging

from markitdown import MarkItDown
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def convert_pdf_to_markdown(pdf_path: str) -> str:
    """Convert a PDF to markdown using MarkItDown backed by Azure Document Intelligence.

    Requires AZURE_DI_ENDPOINT and AZURE_DI_KEY in environment.

    Falls back to basic PDF extraction if Azure DI is not configured.
    """
    endpoint = os.getenv("AZURE_DI_ENDPOINT")
    key = os.getenv("AZURE_DI_KEY")

    logger.info("Converting PDF: %s", pdf_path)

    if endpoint and key:
        try:
            # Try Azure Document Intelligence with API key
            from azure.core.credentials import AzureKeyCredential
            from azure.ai.documentintelligence import DocumentIntelligenceClient

            logger.info("Using Azure Document Intelligence with API key authentication")

            credential = AzureKeyCredential(key)
            client = DocumentIntelligenceClient(endpoint=endpoint, credential=credential)

            md = MarkItDown(docintel_client=client)
            result = md.convert(pdf_path)
            text = result.text_content

            logger.info("Conversion complete — %d characters", len(text))
            return text

        except Exception as e:
            logger.warning(
                "Azure Document Intelligence conversion failed: %s. "
                "Falling back to basic PDF extraction.", e
            )
    else:
        logger.info("Azure DI credentials not configured, using basic PDF extraction")

    # Fallback to basic PDF extraction
    md = MarkItDown()
    result = md.convert(pdf_path)
    text = result.text_content

    logger.info("Conversion complete (basic PDF) — %d characters", len(text))
    return text
