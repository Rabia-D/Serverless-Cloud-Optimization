
import os
import json
import time
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

client = None

def get_llm_decision(state):
    global client

    if client is None:
        client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"]
        )


    prompt = f"""
You are a serverless cloud resource allocation agent.

Current system state:
{json.dumps(state, indent=2)}

An LSTM provides workload predictions.

Your objective is to minimize cold starts while
reducing unnecessary warm resource occupancy.

Choose a warm resource budget between 1 and
the maximum available capacity.

Use only the supplied information.
Do not predict future invocations.
Do not assume unprovided SLA requirements.

Return a JSON object containing:
- warm_budget: integer
- reasoning: brief explanation
"""

    start = time.perf_counter()

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json"
        )
    )

    latency = time.perf_counter() - start

    decision = json.loads(response.text)

    budget = decision["warm_budget"]

    if type(budget) is not int:
        raise ValueError("Invalid warm budget")

    if not 1 <= budget <= state["maximum_capacity"]:
        raise ValueError("Budget exceeds capacity limits")

    return {
        "model": MODEL,
        "warm_budget": budget,
        "reasoning": decision["reasoning"],
        "latency_seconds": latency
    }
