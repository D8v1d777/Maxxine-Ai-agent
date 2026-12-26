# Maxxine - Independent AI Agent Framework

Build AI agents from scratch quickly using multiple framework backends.

## Overview

Maxxine is a unified agent framework that provides a single interface to
multiple AI agent frameworks. Completely separate from the KEN project.

## Supported Frameworks

- LangChain
- LangGraph
- CrewAI
- Pydantic AI
- DSPy
- Semantic Kernel
- Agno
- OpenAI Agents SDK

## Quick Start

```bash
# Activate the virtual environment
C:\Users\Administrator\maxxine\.venv\Scripts\Activate.ps1

# Run an example
python src\examples.py langchain
python src\examples.py crewai
python src\examples.py pydantic_ai
```

```python
from maxxine import MaxxineAgent, AgentConfig, Framework

agent = MaxxineAgent(
    framework=Framework.LANGCHAIN,
    config=AgentConfig(model="gpt-4o-mini", temperature=0.7)
)
result = agent.run("What is the capital of France?")
print(result.output)
```

## Project Structure

```
maxxine/
├── src/
│   ├── maxxine/
│   │   ├── __init__.py      # Base agent framework
│   │   └── backends.py       # Framework-specific backends
│   └── examples.py           # Example agents for each framework
├── config/
│   ├── .env.example          # Environment variables template
│   └── config.yaml           # YAML configuration
├── requirements.txt          # Python dependencies
├── setup.py                  # Package setup
└── README.md                 # This file
```

## License

MIT