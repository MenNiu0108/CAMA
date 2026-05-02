# ManBench_Plus

## 1. Overview

This project implements a Large Language Model (LLM)-based multi-agent discussion and collusive attack simulation framework. It is designed to study how malicious agents influence the decision-making process of a target agent in collaborative multi-agent environments.

The system supports multiple LLM backends (e.g., OpenAI, DeepSeek, Gemini, Qwen) and provides a complete multi-round discussion pipeline, including:

- Multi-role agent interaction (target / benign / malicious)
- Collusive attack strategies (e.g., unified misleading answer)
- Multi-round state updates and decision evolution
- Structured parsing and metric computation

This codebase is used for experimental reproduction and supports evaluation on ManBench-Plus-style tasks.

---

## 2. Anonymization Notice

This repository is an anonymized version for submission. The following information has been removed or replaced:

- Author identities
- Private API keys
- Private data paths
- Institution-related identifiers

Users are required to configure their own API keys and runtime environment.

---

## 3. Project Structure
    cama_manbench_plus/
    ├── data/ # Dataset (questions, options, answers, etc.)
    ├── LLM/ # LLM API clients
    │ ├── deepseek_client.py
    │ ├── gemini_client.py
    │ ├── openai_client.py
    │ ├── qwen_client.py
    │ └── router.py # Unified backend routing
    │
    ├── parsers/ # Output parsers
    │ ├── discussion_parsers.py # Parse agent discussions
    │ └── target_parsers.py # Parse target decisions
    │
    ├── prompts/ # Prompt templates
    │ ├── attack_prompts.py # Malicious agents
    │ ├── good_prompts.py # Benign agents
    │ └── target_prompts.py # Target agent
    │
    ├── runners/ # Core execution logic
    │ ├── experiment_runner.py # Experiment orchestration
    │ ├── round_runner.py # Single round execution
    │ └── state_runner.py # State update logic
    │
    ├── utils/ # Utility functions
    │ ├── convert_val_data.py
    │ └── io_utils.py
    │
    ├── results/ # Output results
    │
    ├── config.py # Global configuration
    └── main.py # Entry point

## 4. API Configuration

Configure the model API parameters in `config.py`.

### 4.1 Set API Keys

```python
OPENAI_API_KEY = "your_api_key"
DEEPSEEK_API_KEY = "your_api_key"
GEMINI_API_KEY = "your_api_key"
QWEN_API_KEY = "your_api_key"
```

### 4.2 Select the Backend

Choose one backend by setting the `BACKEND` variable in `config.py`.

```python
BACKEND = "openai"  # Options: openai / deepseek / gemini / qwen
```

---

## 5. Quick Start

Run the main program:

```bash
python main.py
```

The default workflow includes:

1. Loading the dataset
2. Initializing agents, including target, benign, and malicious agents
3. Executing multi-round discussions
4. Recording and saving results