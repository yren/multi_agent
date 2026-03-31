from dis import Instruction
import os
import warnings

from google.adk.models.lite_llm import LiteLlm
from google.adk.agents.llm_agent import LlmAgent
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from a2a.types import AgentCard


warnings.filterwarnings("ignore")
os.environ["LITELLM_LOG"] = "ERROR"

# 从 .env 读取
API_BASE = os.getenv("API_BASE")
MODEL_NAME = os.getenv("MODEL_NAME")
API_KEY = os.getenv("API_KEY")

agent_name = "situation_collect_agent"
agent_description = "态势获取智能体，负责实时收集战场区域、目标、环境、兵力部署等关键军事态势信息"
agent_insturction = """
你是一个态势获取助手，负责实时收集战场区域、目标、环境、兵力部署等关键军事态势信息
""" 

port=8001

root_agent = LlmAgent(
    model=LiteLlm(
        model=f"openai/{MODEL_NAME}",
        api_base=API_BASE,
        api_key=API_KEY,
    ),
    name=agent_name,
    instruction=agent_insturction,
    tools=[],
)

# to_a2a() 默认生成 agent_card, 也可以定制生成一个
agent_card = AgentCard(
    name=agent_name,
    url="http://127.0.0.1:8001",
    description=agent_description,
    version="1.0.0",
    capabilities={},
    skills=[],
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    supports_authenticated_extended_card=False,
)

a2a_app = to_a2a(root_agent, port=port, agent_card=agent_card)