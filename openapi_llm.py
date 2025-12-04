import os
from openai import OpenAI
from openapi_llm.client.openapi import OpenAPIClient
from dotenv import load_dotenv


load_dotenv()
# Create the client from a spec URL (or file path, or raw string)
service_api = OpenAPIClient.from_spec(
    openapi_spec="https://petstore3.swagger.io/api/v3/openapi.json",
    # The Petstore spec's server URL is relative ("/api/v3"), so provide the full base URL explicitly.
    base_url="https://petstore3.swagger.io/api/v3",
)

# Initialize your chosen LLM provider (e.g., OpenAI)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {
            "role": "user",
            "content": (
                "find pet id 10"
            ),
        },
    ],
    tools=service_api.tool_definitions,  # LLM tool definitions from the client
)

print(response)

# Now actually invoke the OpenAPI call based on the LLM's generated tool call
service_response = service_api.invoke(response)
# assert "inventions" in str(service_response)
print(service_response)