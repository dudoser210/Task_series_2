from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Загружаем несколько моделей
models = {
    "distilgpt2": pipeline("text-generation", model="distilgpt2"),
    "gpt2": pipeline("text-generation", model="gpt2"),
}

class PromptRequest(BaseModel):
    prompt: str
    model_name: str = "distilgpt2"
    max_length: int = 50


@app.get("/")
def root():
    return {"message": "LLM API is working"}


@app.post("/generate")
def generate_text(request: PromptRequest):
    if request.model_name not in models:
        return {"error": "Model not supported"}

    generator = models[request.model_name]

    output = generator(
        request.prompt,
        max_length=request.max_length,
        num_return_sequences=1
    )

    return {
        "model_used": request.model_name,
        "generated_text": output[0]["generated_text"]
    }