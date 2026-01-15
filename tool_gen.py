#!/usr/bin/env python3
"""Generate LangChain tools from petstore_sdk"""

import sys
import inspect
from typing import Any, List
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, 'petstore_sdk_v2')

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from petstore_sdk_v2.openapi_client import PetApi, StoreApi, UserApi, Configuration, ApiClient

def create_tool_schema(method: Any, method_name: str) -> type[BaseModel]:
    """Create a Pydantic schema from method signature"""
    sig = inspect.signature(method)
    fields = {}
    for param_name, param in sig.parameters.items():
      
        # Skip self, kwargs, and parameters starting with underscore (internal params)
        if param_name in ('self', 'kwargs') or param_name.startswith('_'):
            continue

        # Get the annotation, default to Any if not specified
        annotation = param.annotation if param.annotation != inspect.Parameter.empty else Any

        # Get default value
        default = ... if param.default == inspect.Parameter.empty else param.default

        fields[param_name] = (annotation, Field(default=default))
        

    return create_model(f"{method_name}_Schema", **fields)


def wrap_api_as_tools(api_class, api_instance, prefix: str = "") -> List[StructuredTool]:
    """Wrap an API class instance as LangChain tools"""
    tools = []

    for method_name in dir(api_instance):
        # Skip private methods and special methods
        if method_name.startswith('_'):
            continue

        method = getattr(api_instance, method_name)

        # Only include callable methods
        if not callable(method):
            continue

        # Skip methods that end with _with_http_info
        if method_name.endswith('_with_http_info'):
            continue

        # Get method documentation
        doc = inspect.getdoc(method) or f"Call {api_class.__name__}.{method_name}"
        description = doc.split('\n')[0]  # Use first line as description

        # Create the schema
        schema = create_tool_schema(method, method_name)

        # Create wrapper function to handle kwargs
        def make_wrapper(bound_method):
            def wrapper(**kwargs):
                return bound_method(**kwargs)
            return wrapper

        # Create the tool
        # Shorten API class name (e.g., PetApi -> Pet) and limit total length to 64 chars
        api_name = api_class.__name__.replace('Api', '')
        tool_name = f"{prefix}{api_name}_{method_name}"

        # Ensure tool name is max 64 characters
        if len(tool_name) > 64:
            # Remove prefix if too long
            tool_name = f"{api_name}_{method_name}"
            if len(tool_name) > 64:
                # Truncate method name if still too long
                max_method_len = 64 - len(api_name) - 1
                tool_name = f"{api_name}_{method_name[:max_method_len]}"

        tool = StructuredTool.from_function(
            name=tool_name,
            description=description,
            args_schema=schema,
            func=make_wrapper(method),
        )

        tools.append(tool)

    return tools


# Initialize API configuration
config = Configuration()
config.host = "http://petstore.swagger.io/v2"
config.verify_ssl = False  # Disable SSL verification

# Create API client
client = ApiClient(config)

# Create API instances
pet_api = PetApi(client)
store_api = StoreApi(client)
user_api = UserApi(client)

# Generate tools
tools = []
tools.extend(wrap_api_as_tools(PetApi, pet_api, prefix="petstore_"))
tools.extend(wrap_api_as_tools(StoreApi, store_api, prefix="petstore_"))
tools.extend(wrap_api_as_tools(UserApi, user_api, prefix="petstore_"))

print(f"\nGenerated {len(tools)} LangChain tools from petstore_sdk:\n")

for tool in tools:
    print(f"Tool: {tool.name}")
    print(f"Description: {tool.description}")
    print(f"Args Schema: {tool.args_schema.model_json_schema()}")
    print("-" * 80)


# Create agent with tools
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

agent = create_agent(llm, tools, system_prompt="You are a helpful assistant that can interact with the Petstore API. Use the available tools to answer user questions")

# Test the agent
print("\n" + "=" * 80)
print("Testing agent with Petstore API tools")
print("=" * 80 + "\n")

test_query = "retrieve pet with id 9223372036854775807"
print(f"Query: {test_query}\n")

result = agent.invoke({"messages": [HumanMessage(test_query)]})
# print(f"\nResult: {result}")
for res in result['messages']:
  print(res.pretty_repr())
