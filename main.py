import operator
from urllib import response

from langchain import messages
from langgraph.graph import StateGraph,START,END
from langchain_mistralai.chat_models import ChatMistralAI
from tavily import TavilyClient
from typing import Annotated, TypedDict
from langchain.messages import AnyMessage, SystemMessage, HumanMessage
from langchain.tools import tool
from dotenv import load_dotenv
import os


load_dotenv()

model = ChatMistralAI(
    model = "mistral-small-latest",
    api_key = os.getenv("MISTRAL_API_KEY")
)


@tool
def get_inforamation(query: str) -> str:
    """Use this tool for information from the Internet. 
    Args:
        query (str): The query to search for information.
    Returns:
        str: The search results.    
    """
    Client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = Client.search(query)
    return str(response)

tools = [get_inforamation]
tools_dict = {tool.name: tool for tool in tools}

model_with_tools = model.bind_tools(tools)


class state(TypedDict):
    message: Annotated[list[AnyMessage], operator.add]
    

def write_aritcle_node(state: state):
    """Write an article baesd on the message in the state.
    Args:
        state (state): The state containing the message.
        
    Returns:
        str: The written article.
    """
    
    responce = model.invoke({messages: state["message"]})
    
    return {"messages": responce}

def review_aritcle_node(state: state):
    """Review the article based on the message in the state
    Use the tools if necessary to get more information
    Mandatory: If you find that article needs changes provide feedback on what changes are needed and call the tool to get more information. 
                If the article is good, just say 'The article is good.' and does not need any changes.
    Args:
        state (state): The state containing the message.
        
    Returns:
        str: The review of the article.
    """
    
    responce = model_with_tools.invoke(
        [
            SystemMessage(content="""
                          You are a helpful assistant that reviews articles and provides feedback.You can use the tool to get information from the Internet to help you review the article."""),
        ]
        + state["message"]
        + [
            HumanMessage(content="""
                         Review the article and provide feedback. If you need more information, use the tool to get it from the Internet. if the article is good, just say 'The article is good.' and does not need any changes.""")
        ]
    )
    
    return {"messages": responce}


def internet_search_node(state: state):
    """Search for information on the Internet based on the message in the state."""
    
    message = state["message"]
    last_message = message[-1]
    tool_call = last_message.tool_calls[0]
    responce = get_inforamation.invoke(input=tool_call.arguments["query"])
    
    return {"messages": responce}
    

agent_builder = StateGraph(state)


def decide_internet_search(state: state):
    last_message = state["message"][-1]
    if last_message.tool_calls:
        return "internet_search"
    else:
        return END
    

agent_builder.add_node("write_article", write_aritcle_node)
agent_builder.add_node("review_article", review_aritcle_node)
agent_builder.add_node("internet_search", internet_search_node)

agent_builder.add_edge(START, "write_article")
agent_builder.add_edge("write_article", "review_article")
agent_builder.add_edge(
    "review_article", "decide_internet_search", ["internet_search", END]
)

agent_builder.add_edge("internet_search", "write_article")

agent = agent_builder.compile()

agent.invoke({"message": [
    HumanMessage(content="Write an article about the benefits of exercise.")
]})

print(response["message"][-2].pretty_print())
print(response["message"][-1].pretty_print())