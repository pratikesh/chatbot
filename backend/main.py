import base64
import json
from pathlib import Path
import httpx
from anthropic import Anthropic
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR.parent / "frontend" / "index.html"
MODEL = "claude-haiku-5-5"
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
MAX_BYTES = 5 * 1024 * 1024  # 5 MB

app = FastAPI()
llm = Anthropic()  # reads ANTHROPIC_API_KEY from your environment


class AltResult(BaseModel):
    alt_text: str = Field(max_length=125)   # accessibility guidance: keep alt text short
    caption: str = Field(max_length=200)
    text: str = ""


PROMPTS = {
    "image": (
        "Describe the visual content of this image. Do not transcribe any text in it.\n"
        "Write:\n"
        "1. alt_text: under 100 characters, for screen readers. Describe what is visible. "
        "Do not start with 'Image of' or 'Picture of'.\n"
        "2. caption: one sentence under 200 characters.\n"
        'Respond with only valid JSON: {"alt_text": "...", "caption": "..."}'
    ),
    "image_text": (
        "Look at this image and write:\n"
        "1. alt_text: under 100 characters, describing the visual content.\n"
        "2. caption: one sentence under 200 characters.\n"
        "3. text: all text visible in the image, copied exactly, in reading order. "
        "Use an empty string if there is no text.\n"
        'Respond with only valid JSON: {"alt_text": "...", "caption": "...", "text": "..."}'
    ),
}



def generate_alt_and_caption(image_bytes: bytes, media_type: str,  mode: str) -> AltResult:
    if media_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type. Use JPEG, PNG, WebP, or GIF.")
    if len(image_bytes) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 5 MB.")

    data = base64.standard_b64encode(image_bytes).decode("utf-8")
    response = llm.messages.create(
        model=MODEL,
        max_tokens=1024 if mode == "image_text" else 300,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
                {"type": "text", "text": PROMPTS[mode]},
            ],
        }],
    )

    text = next((b.text for b in response.content if b.type == "text"), "").strip()
    # Remove ```json fences if the model adds them
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        return parse_alt_result(text, mode)
    except (ValueError, ValidationError, TypeError):
        raise HTTPException(status_code=502, detail="The model returned an invalid result. Try again.")

def parse_alt_result(text: str, mode: str) -> AltResult:
    # Take only the part between the first "{" and the last "}"
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")

    # Trim instead of rejecting when the model runs slightly long
    alt = str(data.get("alt_text", "")).strip()[:125]
    caption = str(data.get("caption", "")).strip()[:200]
    extracted_text = str(data.get("text", "")).strip() if mode == "image_text" else ""
    if not alt or not caption:
        raise ValueError("Missing alt_text or caption")
    return AltResult(alt_text=alt, caption=caption, text=extracted_text)


@app.post("/generate/upload")
async def from_upload(file: UploadFile = File(...), mode: str = Form("image")):
    data = await file.read()
    result = generate_alt_and_caption(data, file.content_type or "", mode)
    return {"source": file.filename, **result.model_dump()}


@app.post("/generate/url")
def from_url(url: str = Form(...), mode: str = Form("image")):
    if not url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Enter a full URL starting with http:// or https://")
    try:
        response = httpx.get(url, follow_redirects=True, timeout=15)
        response.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(status_code=400, detail="Could not fetch that image URL.")

    media_type = response.headers.get("content-type", "").split(";")[0].strip()
    result = generate_alt_and_caption(response.content, media_type, mode)
    return {"source": url, **result.model_dump()}


@app.get("/")
def index():
    return FileResponse(FRONTEND_FILE)