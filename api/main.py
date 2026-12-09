
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.translate import translate_sentence


# Create FastAPI application
app = FastAPI(
    title="Attention Visualizer API",
    description="English to French translation using Seq2Seq with Bahdanau Attention",
    version="1.0.0"
)


# Request schema
class TranslationRequest(BaseModel):
    sentence: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Attention Visualizer API is running!"
    }


# Translation endpoint
@app.post("/translate")
def translate(request: TranslationRequest):

    if not request.sentence.strip():
        raise HTTPException(
            status_code=400,
            detail="Sentence cannot be empty."
        )

    try:
        translation, source_tokens, attention = translate_sentence(
            request.sentence
        )

        return {
            "source_sentence": request.sentence,
            "translated_sentence": translation,
            "source_tokens": source_tokens,
            "attention_steps": len(attention),
            "attention_weights": [
                weights.tolist() for weights in attention
            ]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
