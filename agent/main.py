from fastapi import FastAPI
from pydantic import BaseModel
from agent import StudyAgent

app = FastAPI()

agent = StudyAgent()

class QuestionRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "AI Study Agent is working"}

@app.post("/ask")
def ask_agent(request: QuestionRequest):
    response = agent.run(request.question)
    return {"response": response}