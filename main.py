import os

from dotenv import load_dotenv
from fastapi import FastAPI
from openai import OpenAI
from pydantic import BaseModel
from scalar_fastapi import get_scalar_api_reference

load_dotenv()


class PromptRequest(BaseModel):
    prompt: str


class PromptResponse(BaseModel):
    reply: str


def openrouter_client() -> OpenAI:
    return OpenAI(
        base_url=os.getenv("OPENROUTER_BASE_URL"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )


app = FastAPI()


@app.get("/docs-scalar")
def docs_scalar():
    return get_scalar_api_reference(title=app.title, openapi_url=app.openapi_url)


@app.post("/chat", response_model=PromptResponse)
def chat(body: PromptRequest) -> PromptResponse:
    completion = openrouter_client().chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL"),
        messages=[
            {"role": "user", "content": body.prompt},
            {"role": "system", "content": "You are a helpful assistant."},
        ],
    )
    reply = completion.choices[0].message.content or ""
    
    return PromptResponse(reply=reply)
