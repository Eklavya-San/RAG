import os
import tempfile
import docx2txt
import pandas as pd
from pptx import Presentation
from PIL import Image
from src.config.logger import log as logger
from src.services.rag_services.vision_parser import parse_pdf_to_markdown
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

try:
    import tiktoken
    _tokenizer = tiktoken.get_encoding("cl100k_base")  # close approximation for nomic-embed-text
    def _token_len(text: str) -> int:
        return len(_tokenizer.encode(text, disallowed_special=()))
    TOKEN_COUNTER_AVAILABLE = True
except ImportError:
    _token_len = len  # Graceful fallback to character count
    TOKEN_COUNTER_AVAILABLE = False
    logger.warning("tiktoken not installed — falling back to character-based chunking.")


# Keep OCR check for legacy fallback
try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("pytesseract OCR not installed. Legacy fallback OCR will be unavailable.")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from pptx import Presentation
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False


def extract_text(file_path: str, file_type: str) -> str:
    """
    Extract text/markdown from the document.
    PDFs and Images are routed to the vision-based Marker parser.
    Other formats use their respective text extractors.
    """
    logger.info(f"Extracting text from: {file_path} (Type: {file_type})")
    _, file_extension = os.path.splitext(file_type.lower())
    text = ""

    if file_extension == ".pdf":
        try:
            # Vision-based Marker parser
            text = parse_pdf_to_markdown(file_path)
        except Exception as e:
            logger.error(f"Vision parser failed on PDF, raising exception: {e}")
            raise ValueError(f"Failed to read PDF with Marker: {e}")

    elif file_extension in [".jpg", ".jpeg", ".png", ".tiff", ".bmp"]:
        # Convert image to PDF page first so we can run Marker vision layout recognition on it
        text = extract_text_from_image_via_pdf(file_path)

    elif file_extension in [".txt", ".md", ".log", ".csv"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    elif file_extension == ".docx":
        text = docx2txt.process(file_path)

    elif file_extension == ".doc":
        text = extract_text_from_doc(file_path)

    elif file_extension in [".xlsx", ".xls"] and PANDAS_AVAILABLE:
        text = extract_text_from_excel(file_path)

    elif file_extension == ".pptx" and PPTX_AVAILABLE:
        text = extract_text_from_pptx(file_path)

    return text


def extract_text_from_image_via_pdf(file_path: str) -> str:
    """
    Convert an image into a temporary single-page PDF, then run Marker vision parser.
    """
    temp_pdf_path = None
    try:
        logger.info(f"Converting image {file_path} to temporary PDF for vision parsing...")
        img = Image.open(file_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        temp_dir = tempfile.gettempdir()
        temp_pdf_path = os.path.join(temp_dir, f"{os.path.basename(file_path)}_temp.pdf")
        img.save(temp_pdf_path, "PDF", resolution=100.0)
        
        text = parse_pdf_to_markdown(temp_pdf_path)
        return text
    except Exception as e:
        logger.error(f"Image vision-based conversion failed: {e}")
        if OCR_AVAILABLE:
            logger.info("Falling back to legacy pytesseract OCR...")
            return extract_text_from_image_pytesseract(file_path)
        return ""
    finally:
        if temp_pdf_path and os.path.exists(temp_pdf_path):
            try:
                os.remove(temp_pdf_path)
            except Exception as cleanup_err:
                logger.warning(f"Failed to delete temp PDF file {temp_pdf_path}: {cleanup_err}")


def extract_text_from_image_pytesseract(file_path: str) -> str:
    """Legacy fallback OCR using PyTesseract"""
    try:
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        logger.error(f"PyTesseract OCR failed: {e}")
        return ""


def extract_text_from_doc(file_path: str) -> str:
    """Extract text from .doc files using antiword utility if available"""
    try:
        import subprocess
        result = subprocess.run(["antiword", file_path], capture_output=True, text=True)
        return result.stdout
    except Exception as e:
        logger.warning(f"Antiword execution failed: {e}")
        return "Unable to extract text from .doc file. Convert to .docx"


def extract_text_from_excel(file_path: str) -> str:
    """Extract text from Excel files"""
    if not PANDAS_AVAILABLE:
        return ""
    try:
        excel_file = pd.ExcelFile(file_path)
        text = ""
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            text += f"Sheet: {sheet_name}\n"
            text += df.to_string() + "\n\n"
        return text
    except Exception as e:
        logger.error(f"Excel extraction failed: {e}")
        return ""


def extract_text_from_pptx(file_path: str) -> str:
    """Extract text from PowerPoint files"""
    if not PPTX_AVAILABLE:
        return ""
    try:
        prs = Presentation(file_path)
        text = ""
        for i, slide in enumerate(prs.slides):
            text += f"Slide {i+1}:\n"
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"  # type: ignore
            text += "\n"
        return text
    except Exception as e:
        logger.error(f"PPTX extraction failed: {e}")
        return ""


def chunk_text(
    text: str,
    child_chunk_size: int = 150,   # ~150 tokens for child (was 400 chars)
    parent_chunk_size: int = 450,  # ~450 tokens for parent (was 1200 chars)
    overlap: int = 30,             # ~30 tokens overlap
) -> list[dict]:
    """
    Two-level parent-child chunking strategy.

    - Child chunks (small) are embedded and stored in Qdrant for retrieval.
    - Each child carries its parent text in the payload so the LLM receives
      the larger context window when generating an answer.
    - Token count is used if tiktoken is available; otherwise falls back to character count.

    Returns list of dicts:
        {
            "text": str,          # child chunk text (used for embedding)
            "parent_text": str,   # parent chunk text (passed to LLM)
            "section": str,       # header breadcrumb
        }
    """
    if not text.strip():
        return []

    logger.info(f"Chunking document (length: {len(text)} chars) with parent-child strategy...")

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    try:
        header_splits = markdown_splitter.split_text(text)
    except Exception as e:
        logger.warning(f"Markdown header splitting failed: {e}. Falling back to flat text splitter.")
        from langchain_core.documents import Document
        header_splits = [Document(page_content=text, metadata={})]

    # Parent splitter — larger chunks for LLM context
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=overlap,
        length_function=_token_len
    )

    # Child splitter — smaller chunks for retrieval precision
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=overlap // 2,
        length_function=_token_len
    )

    final_chunks = []
    for doc in header_splits:
        # Build section breadcrumb
        header_keys = ["Header 1", "Header 2", "Header 3"]
        sections = [doc.metadata[k] for k in header_keys if k in doc.metadata]
        section_name = " > ".join(sections) if sections else "General"

        # Split into parent chunks first
        parent_docs = parent_splitter.split_documents([doc])
        for parent_doc in parent_docs:
            parent_text = parent_doc.page_content

            # Split each parent into child chunks
            child_docs = child_splitter.split_documents([parent_doc])
            for child_doc in child_docs:
                final_chunks.append({
                    "text": child_doc.page_content,       # embedded + retrieved
                    "parent_text": parent_text,            # sent to LLM
                    "section": section_name
                })

    logger.info(f"Created {len(final_chunks)} child chunks (parent-child strategy).")
    return final_chunks
