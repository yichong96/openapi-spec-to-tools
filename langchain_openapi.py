import yaml

from langchain_community.agent_toolkits.openapi.spec import reduce_openapi_spec
from langchain_community.utilities.requests import RequestsWrapper

ALLOW_DANGEROUS_REQUEST=True
from dotenv import load_dotenv

load_dotenv()


with open("ticketmaster.yaml") as f:
    raw_petstore_api_spec = yaml.load(f, Loader=yaml.Loader)

petstore_api_spec = reduce_openapi_spec(raw_petstore_api_spec)

# print(f"petstore reduced spec: {petstore_api_spec}")

headers = {
    "Content-Type": "application/json"
}

requests_wrapper = RequestsWrapper(headers=headers)

endpoints = [
    (route, operation)
    for route, operations in raw_petstore_api_spec["paths"].items()
    for operation in operations
    if operation in ["get", "post"]
]

from langchain_community.agent_toolkits.openapi import planner
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.0)

petstore_agent = planner.create_openapi_agent(
    petstore_api_spec,
    requests_wrapper,
    llm,
    allow_dangerous_requests=ALLOW_DANGEROUS_REQUEST,
)

user_query = (
    "what are the upcoming classical piano concerts available ?"
)

petstore_agent.invoke(user_query)