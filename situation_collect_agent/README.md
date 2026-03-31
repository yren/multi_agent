# agent-card.json

```text

http://localhost:8001/.well-known/agent-card.json

adk web
adk run my_agent
```

```
conda create -n adk_313 python=3.13 -y
conda activate adk_313

pip install google-adk[all]==1.27.5
pip install google-adk[a2a]==1.27.5
pip install google-adk[extensions]==1.27.5

adk create my_agent

adk web --host 0.0.0.0 --port 8000

https://google.github.io/adk-docs/agents/models 
```
