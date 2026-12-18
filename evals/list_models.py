import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY"),
)

print("BASE:", client.base_url)
models = sorted(m.id for m in client.models.list().data)
print(f"\n{len(models)} models available:\n")
for m in models:
    print("  ", m)