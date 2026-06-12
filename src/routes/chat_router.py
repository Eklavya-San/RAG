from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from src.services.content_discussions.index import discussion
from typing import List
import base64
from pdf2image import convert_from_bytes
from io import BytesIO


router = APIRouter()


@router.post("/img-chat1")
async def chat_image_endpoint1(message: str = Form(...), images: List[UploadFile] = File(...)):
    if not images:
        raise HTTPException(status_code=400, detail="No images uploaded")

    image_b64_list: list[str] = []

    for img in images:
        if not img.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail=f"Invalid file type: {img.filename}")

        content = await img.read()
        image_b64 = base64.b64encode(content).decode("utf-8")
        image_b64_list.append(image_b64)

    response = await discussion(query=message, images_b64=image_b64_list)

    return {"response": response, "images_received": len(image_b64_list)}


@router.post("/img-chat")
async def chat_image_endpoint(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "No files uploaded")

    images_b64: list[str] = []

    for file in files:
        content = await file.read()

        # ---------- IMAGE ----------
        if file.content_type.startswith("image/"):
            image_b64 = base64.b64encode(content).decode("utf-8")
            images_b64.append(image_b64)

        # ---------- PDF ----------
        elif file.content_type == "application/pdf":
            pages = convert_from_bytes(content, dpi=300)

            for page in pages:
                buffer = BytesIO()
                page.save(buffer, format="PNG")
                image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                images_b64.append(image_b64)

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")

    if not images_b64:
        raise HTTPException(400, "No images extracted from files")

    response = await discussion(images_b64=images_b64)

    return {
        "response": response,
        "total_images_sent": len(images_b64),
    }
