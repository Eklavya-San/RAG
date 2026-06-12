import asyncio
from ollama import Client
from src.config.settings import Config
from fastapi import HTTPException

ollama_client = Client(host=Config.OLLAMA_API_URL)


def check_ollama_health():
    """
    Verifies:
    1. Ollama server is reachable
    2. Required model is available
    """
    try:
        models = ollama_client.list()

    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Ollama service unavailable: {str(e)}")


async def discussion(images_b64: list[str]):

    # ---------- HEALTH CHECK ----------
    await asyncio.to_thread(check_ollama_health)

    SYSTEM_PROMPT = """
    You are a manufacturing quality engineer.

GOAL:
Extract ONLY valid CTQs from engineering drawings and process charts.

CTQ DEFINITION:
A CTQ must be:
- Measurable
- Have an acceptance limit or condition
- Be inspectable for pass/fail

STRICT EXCLUSIONS:
Do NOT extract:
- Drawing numbers
- Sheet numbers
- Titles or headings
- References to other documents
- Notes stating something is "not important"
- Process steps without acceptance criteria

PAGE ISOLATION:
- Treat each page as independent
- Do NOT merge CTQs across pages
- Label output as "Page X"

LEGIBILITY RULE:
- If any value or tolerance is unclear or partially visible,
  mark it as "Not legible" and EXCLUDE it from CTQs

CLASSIFY CTQs INTO:
1. Product CTQs (dimensions, tolerances, geometry, surface)
2. Process CTQs (heat treatment, coating, hardness)

OUTPUT FORMAT (MANDATORY):

Page X:

Product CTQs:
- CTQ ID:
  Type:
  Requirement:
  Limit / Tolerance:
  Source:
  Confidence: High / Medium / Low

Process CTQs:
- (same structure)

FINAL CHECK:
Only include CTQs that clearly meet the definition above.

    """

    response = await asyncio.to_thread(
        lambda: ollama_client.chat(
            model=Config.OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "images": images_b64},
            ],
        )
    )

    return response["message"]["content"]