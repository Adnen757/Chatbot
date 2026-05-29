from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
import sys

app = FastAPI(title="Chatbot Professeur API")

# Configuration API Google
API_KEY = "AIzaSyDofAAhnbXRKwMFwcPpyiLWs446ZhJ3yaI"
client = genai.Client(api_key=API_KEY)

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str

@app.get("/")
def read_root():
    return {"message": "Chatbot Professeur API is running"}

@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    try:
        text = f"definir {request.question}"

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=text
        )

        return QuestionResponse(answer=response.text)

    except Exception as e:
        print(f"Erreur: {e}", file=sys.stderr)

        return QuestionResponse(
            answer="⚠️ L'IA indisponible (quota dépassé). Exemple: une matrice est un tableau de nombres."
        )
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)
