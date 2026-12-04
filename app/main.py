import os
from contextlib import asynccontextmanager
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import RobertaTokenizer

MODEL_PATH = os.getenv("MODEL_PATH", "model/model.onnx")
ml_state = {}


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class PredictResponse(BaseModel):
    text: str
    label: str
    positive: bool
    confidence: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_state["tokenizer"] = RobertaTokenizer.from_pretrained("roberta-base")
    if os.path.exists(MODEL_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        ml_state["session"] = ort.InferenceSession(
            MODEL_PATH, sess_options=opts)
    else:
        ml_state["session"] = None
    yield
    ml_state.clear()

app = FastAPI(title="Sentiment ONNX API", lifespan=lifespan)


@app.get("/health")
def health():
    if ml_state.get("session") is None or ml_state.get("tokenizer") is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_loaded": True}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    cleaned = body.text.strip()
    if not cleaned:
        raise HTTPException(
            status_code=422, detail="Text cannot be whitespace only")

    session = ml_state.get("session")
    tokenizer = ml_state.get("tokenizer")
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    try:
        inputs = tokenizer(
            cleaned,
            return_tensors="np",
            truncation=True,
            max_length=512
        )
        ort_inputs = {
            session.get_inputs()[0].name: inputs["input_ids"].astype(np.int64),
            session.get_inputs()[
                1].name: inputs["attention_mask"].astype(np.int64)
        }
        outputs = session.run(None, ort_inputs)
        logits = outputs[0][0]

        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        pred_idx = int(np.argmax(probs))
        confidence = float(np.max(probs))
        label = "positive" if pred_idx == 1 else "negative"

        return PredictResponse(
            text=cleaned,
            label=label,
            positive=bool(pred_idx),
            confidence=round(confidence, 4)
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Inference failure: {str(exc)}")
