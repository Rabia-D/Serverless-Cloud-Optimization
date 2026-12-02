from google import genai
import os
import time

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

prompt = """
You are a serverless cloud resource optimization agent.

Current system conditions:
- Total functions: 424
- Maximum warm capacity: 80
- Current warm functions: 80
- Recent idle warm rate: 63%
- Recent cold-start rate: 3%
- Workload predictions are provided by an LSTM.

Your goal is to balance cold-start reduction
and resource efficiency.

Recommend:
1. Number of functions to keep warm.
2. Resource allocation strategy.
3. Brief reasoning behind your decision.

Do not predict future invocations.
"""

start = time.perf_counter()

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

elapsed = time.perf_counter() - start

print("LLM REASONING:")
print(response.text)
print("\nDecision latency:", round(elapsed, 3), "seconds")