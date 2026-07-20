import os
import requests
from dotenv import load_dotenv

# Load environment variables from .env file (automatically climbs directories to find it)
load_dotenv()

# Retrieve the NVIDIA API Key
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not NVIDIA_API_KEY:
    raise ValueError(
        "NVIDIA_API_KEY environment variable not found. "
        "Please ensure it is set in your .env file in the project root."
    )

# Nvidia API Chat Completions endpoint
invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
stream = False

headers = {
    "Authorization": f"Bearer {NVIDIA_API_KEY}",
    "Accept": "text/event-stream" if stream else "application/json",
}

# Payload with model parameters
payload = {
    "messages": [
        {
            "role": "user",
            "content": "హలో! మీరు ఎలా సహాయపడగలరు?"  # Default Telugu prompt: "Hello! How can you help?"
        }
    ],
    "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "max_tokens": 1024,  # Reduced default tokens to avoid excessive cost/time, but adjustable
    "reasoning_budget": 256,
    "stream": stream,
    "temperature": 0.6,
    "top_p": 0.95
}

print("NVIDIA API కి రిక్వెస్ట్ పంపుతోంది... (Sending request to NVIDIA API...)")

try:
    response = requests.post(invoke_url, headers=headers, json=payload, stream=stream)
    response.raise_for_status()
    
    if stream:
        for line in response.iter_lines():
            if line:
                print(line.decode("utf-8"))
    else:
        result = response.json()
        print("\nస్పందన (Response):\n")
        # Pretty print response content
        if "choices" in result and len(result["choices"]) > 0:
            print(result["choices"][0]["message"]["content"])
        else:
            print(result)

except requests.exceptions.RequestException as e:
    print(f"API రిక్వెస్ట్ విఫలమైంది (API request failed): {e}")
