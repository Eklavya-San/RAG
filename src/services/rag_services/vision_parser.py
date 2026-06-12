import os
from src.config.logger import log as logger

_converter_instance = None

def get_converter_instance():
    """
    Lazy load Marker models and instantiate PdfConverter to conserve VRAM/RAM until needed.
    """
    global _converter_instance
    if _converter_instance is None:
        logger.info("Initializing Marker models (Surya DLR/TSR)... This may take some time.")
        try:
            from marker.models import create_model_dict
            from marker.converters.pdf import PdfConverter
            
            logger.info("Loading model artifacts...")
            artifact_dict = create_model_dict()
            
            logger.info("Instantiating PdfConverter...")
            _converter_instance = PdfConverter(artifact_dict=artifact_dict)
            logger.info("Marker models loaded and converter instantiated successfully.")
        except Exception as e:
            logger.error(f"Failed to load Marker models: {e}")
            raise RuntimeError(f"Marker initialization error: {e}")
    return _converter_instance


def parse_pdf_to_markdown(file_path: str) -> str:
    """
    Converts a PDF file to clean Markdown using Marker's vision-based pipeline.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found at: {file_path}")

    # Get the global converter instance
    converter = get_converter_instance()

    logger.info(f"Running Marker vision-based extraction on: {file_path}")
    try:
        rendered = converter(file_path)
        
        # Access the markdown attribute from MarkdownOutput
        full_text = rendered.markdown
        
        if not full_text:
            raise ValueError("Marker extracted empty text from document.")
            
        logger.info(f"Marker vision extraction complete for {os.path.basename(file_path)}. Extracted {len(full_text)} characters.")
        return full_text
    except Exception as e:
        logger.error(f"Marker conversion failed for {file_path}: {e}")
        raise RuntimeError(f"Vision parsing failed: {e}")
