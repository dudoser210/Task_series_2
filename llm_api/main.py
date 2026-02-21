from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# создаем приложение
app = FastAPI()

# загружаем модель один раз при старте
sentiment_model = pipeline("sentiment-analysis")

# схема входных данных
class TextRequest(BaseModel):
    text: str

# тестовый endpoint
@app.get("/")
def read_root():
    return {"message": "Sentiment API is working"}

# основной endpoint
@app.post("/predict")
def predict_sentiment(request: TextRequest):
    result = sentiment_model(request.text)
    return {"result": result}