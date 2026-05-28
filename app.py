from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle

app = FastAPI()

with open("news_classifier.pkl", "rb") as f:
    model = pickle.load(f)

label_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}


class ArticleRequest(BaseModel):
    text: str

class BatchRequest(BaseModel):
    texts: list[str]


@app.post("/predict")
def predict(request: ArticleRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty")
    prediction = model.predict([request.text])[0]
    return {"prediction": label_map.get(prediction, "Unknown")}


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list must not be empty")
    if len(request.texts) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 articles allowed")
    predictions = model.predict(request.texts)
    return {"predictions": [label_map.get(p, "Unknown") for p in predictions]}