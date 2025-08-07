import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List, Union
import logging
from fastapi.responses import Response
from fastapi import Request, HTTPException
import os
from dotenv import load_dotenv

load_dotenv()

# === Monitoring ===
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

# === Prometheus Metrics ===
REQUEST_COUNT = Counter("api_requests_total", "Total API Requests", ["method", "endpoint"])
REQUEST_LATENCY = Histogram("api_request_duration_seconds", "Request latency", ["endpoint"])
PREDICTION_LATENCY = Histogram("model_prediction_latency_seconds", "Model prediction latency")
PREDICTION_COUNTER = Counter("model_predictions_total", "Model predictions count", ["label"])

# === Load ONNX + Tokenizer ===
onnx_path = "model_int8.onnx"
tokenizer_path = "tokenizer.json"
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
tokenizer = Tokenizer.from_file(tokenizer_path)

# === FastAPI ===
app = FastAPI()

# === Logging setup ===
logging.basicConfig(level=logging.INFO)

# === Label map ===
id2label = {0: "negative", 1: "positive"}

# === Input schema ===
class BatchInput(BaseModel):
    texts: List[str]

def softmax(x: float, axis: int = 1) -> float:
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / e_x.sum(axis=axis, keepdims=True)

# === Helper: tokenize batch ===
def tokenize_batch(texts: Union[str, List[str]], max_len: int = 256) -> dict:
    PAD_TOKEN_ID = 0
    if isinstance(texts, str):
        texts = [texts]

    encodings = tokenizer.encode_batch(texts)
    input_ids, attention_masks = [], []

    for enc in encodings:
        ids = enc.ids[:max_len]
        mask = enc.attention_mask[:max_len]
        pad_len = max_len - len(ids)

        input_ids.append(ids + [PAD_TOKEN_ID] * pad_len)
        attention_masks.append(mask + [0] * pad_len)

    return {
        "input_ids": np.array(input_ids, dtype=np.int64),
        "attention_mask": np.array(attention_masks, dtype=np.int64),
    }

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": session is not None,
        "tokenizer_loaded": tokenizer is not None
    }

@app.get("/metrics")
async def metrics(request: Request):
    #return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    if request.headers.get("x-metrics-token") != os.getenv("METRICS_TOKEN"):
        raise HTTPException(status_code=403, detail="Forbidden")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
# === Predict route ===
@app.post("/predict")
def predict(data: BatchInput, request: Request):
    token = request.headers.get("x-api-token")
    if token != os.getenv("API_TOKEN"):
        raise HTTPException(status_code=403, detail="Forbidden")
    REQUEST_COUNT.labels(method="POST", endpoint="/predict").inc()
    with REQUEST_LATENCY.labels(endpoint="/predict").time():
        if len(data.texts) > 32:
            return {"error": "Batch size exceeds limit (max 50)"}

        start = time.time()
        inputs = tokenize_batch(data.texts)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        with PREDICTION_LATENCY.time():
            outputs = session.run(None, {
                "input_ids": input_ids,
                "attention_mask": attention_mask
            })

        probs = softmax(outputs[0], axis=1)
        preds = probs.argmax(axis=1)

        results = []
        for i, pred in enumerate(preds):
            label = id2label[pred]
            confidence = float(round(probs[i][pred], 4))
            result = {"label": label, "confidence": confidence}
            results.append(result)

            # === Prometheus prediction count ===
            PREDICTION_COUNTER.labels(label=label).inc()

        end = time.time()
        latency = round((end - start) * 1000, 2)

        logging.info(f"📝 Received {len(data.texts)} texts | ⏱️ {latency}ms")
        for i, text in enumerate(data.texts):
            logging.info(f"[{i}] Len: {len(text)} chars | Prediction: {results[i]}")

        return {
            "results": results,
            "latency_ms": float(latency)
        }
