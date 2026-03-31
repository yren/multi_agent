from host_agent.host_agent import HostAgent
import httpx
# 先创建异步 HTTP 客户端
http_client = httpx.AsyncClient()

root_agent = HostAgent(['http://127.0.0.1:8001'], http_client).create_agent()
