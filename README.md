# CAMA

This repository provides the code and data used in our paper. It mainly contains two experimental platforms:

1. **SMAC Platform**  
   A cooperative multi-agent reinforcement learning platform based on the StarCraft Multi-Agent Challenge (SMAC), used to evaluate the attack effectiveness of CAMA in cooperative MARL scenarios.

2. **ManBench-Plus Platform**  
   An LLM-based multi-agent discussion platform, used to evaluate the collusive attack capability of CAMA in LLM-based multi-agent discussion scenarios.

The two platforms correspond to the following directories:

```text
cama_smac/
cama_menbench_plus/
```

Specifically, `cama_smac/` contains the attack training and execution code for the SMAC environment, while `cama_menbench_plus/` contains the multi-agent discussion, collusive attack, result logging, and evaluation code for the ManBench-Plus environment.