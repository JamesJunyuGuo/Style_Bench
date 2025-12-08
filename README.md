# StyleBench: Evaluating Reasoning Strategies in Large Language Models

How should an AI think? StyleBench is a comprehensive benchmark for systematically evaluating how different reasoning styles—like Chain-of-Thought (CoT) and Tree-of-Thought (ToT)—affect LLM performance across diverse tasks and model scales. We explore the fundamental question: **What is the optimal way for a model to structure its own reasoning?**   


[![arXiv](https://img.shields.io/badge/arXiv-2502.12391-b31b1b.svg)](https://arxiv.org/pdf/2509.20868) 

### ⚙️ Getting Started

We recommend creating separate conda environments for **prompt generation** and **model inference** to avoid dependency conflicts and ensure optimal performance.

#### Environment Setup

**1. Create the prompt generation environment**
```bash
conda create -n stylebench-prompt python=3.10
conda activate stylebench-prompt
pip install -r config/prompt_config.txt
```

**Generate the benchmark datasets**
```bash
bash scripts/data_prepare/make_datasets.sh
```

**2. Create the model inference environment**
```bash
conda create -n stylebench-inference python=3.10
conda activate stylebench-inference
pip install -r config/inference_config.txt
```


```bash
# For prompt generation
conda activate stylebench-inference

# Run your inference scripts here
bash scripts/inference/run_llama.sh
```
### 📋 Requirements

- Python 3.10+
- CUDA-compatible GPU (recommended)
- 16GB+ RAM for large model inference
- See `config/prompt_config.txt` and `config/inference_config.txt` for detailed dependencies


### 📊 Key Findings

- Large models (>15B) consistently outperform smaller counterparts across all thinking styles
- CoT and CoD show the most stable performance across different model scales
- GSM8K achieves highest accuracy scores, while AIME and Game24 remain challenging
- Significant variation in reasoning style effectiveness across model architectures

### 📊 Results & Visualizations
All evaluation results and visualizations are available in the `./analysis_results/` folder:

- **Interactive Dashboard:** `results_visualization.html` - Complete visualization suite
- **CSV Files:** Aggregated performance metrics and raw data
- **PDF Plots:** Publication-ready heatmaps and bar charts for academic papers

**Local Access:**
```bash
# After cloning the repository
open analysis_results/results_visualization.html  # macOS
# or
xdg-open analysis_results/results_visualization.html  # Linux
# or double-click the file in Windows Explorer
```
**Additional Files:**
- CSV data files with model performance metrics
- PDF visualizations for academic publications

### 🎯 Thinking Styles Evaluated

StyleBench evaluates five distinct reasoning approaches:

- **Chain-of-Thought (CoT)** - Step-by-step reasoning
- **Sketch-of-Thought (SoT)** - High-level planning before detailed reasoning  
- **Chain-of-Draft (CoD)** - Iterative refinement approach
- **Tree-of-Thought (ToT)** - Exploring multiple reasoning paths
- **Algorithm-of-Thought (AoT)** - Structured algorithmic reasoning


### 🧠 Models for Evaluation

We evaluate a broad spectrum of LLMs across **small**, **medium**, and **large** scales.

**Small-scale models** (< 5B parameters)  
- Gemma-270M (Google)  
- Qwen-0.5B (Alibaba)  
- DeepSeek-R1-Distill-Qwen-1.5B (DeepSeek AI)  
- Gemma-2B (Google)  
- Qwen-3B (Alibaba)  
- Phi-3-Mini-4K-Instruct-3.8B (Microsoft)  

These models are optimized for efficiency, with the distilled DeepSeek model and instruction-tuned Phi-3 providing specific insights into compact reasoning capabilities.

---

**Medium-scale models** (5B–15B parameters)  
- Mistral-7B (Mistral AI)  
- Qwen-7B (Alibaba)  
- Llama-8B (Meta)  
- Gemma-9B (Google)  

These models represent a practical sweet spot, balancing strong reasoning performance with deployability.

---

**Large-scale models** (> 15B parameters)  
- GPT-OSS-20B (OpenAI)  
- Qwen-32B (Alibaba)  
- Llama-70B (Meta)  
- Qwen-72B (Alibaba)  
- GPT-OSS-120B (OpenAI)  

This group enables the study of advanced reasoning emergence at scale, with the recently released GPT-OSS series providing valuable performance baselines for large models.

### 📚 Tasks for Testing
- **Math**: GSM8k, AIME  
- **Question Answering**: CommonsenseQA, LogiQA  
- **Coding**: HumanEval, MBPP  
- **Puzzle**: Game24  


### 📂 Repository Structure

- `analysis_results/` — summary statistics and visualizations of evaluation results  
  - `*.csv`: aggregated correctness, token usage  
  - `*.pdf`: plots (barplots, boxplots, heatmaps)  
  - `visualize_results.py`: script to generate plots  

- `config/` — configuration utilities for prompting and styles  
  - `prompt.py`: prompt templates  
  - `cod/`: Chain-of-Draft specific configs  

- `dataset/` — scripts for dataset preparation and subsampling  
  - `prepare_*.py`: preprocessing scripts for different benchmarks (Game24, HumanEval, MBPP, Sudoku, etc.)  
  - `subsample.py`: random subsampling utility  

- `inference/` — inference entrypoints for each model family  
  - `deepseek.py`, `gemma.py`, `gpt.py`, `llama.py`, `mistral.py`, `phi.py`, `qwen.py`  
  - `api.py`: API-based inference helper  

- `input_data/` — raw input JSONL files for benchmarks  
  - Includes AIME, GSM8K, CommonsenseQA, LogiQA, HumanEval, MBPP, Sudoku  

- `processed_data/` — intermediate results after preprocessing (per model family)  

- `prompt_data/` — finalized prompt datasets used for evaluation  
  - JSONL prompts for AIME, GSM8K, Game24, CommonsenseQA, LogiQA  

- `results/` — model responses and outputs, organized by model family  
  - Subfolders: `deepseek`, `gemma270m`, `gemma2b`, `gemma9b`, `gptoss20b`, `gptoss120b`, `llama8b`, `llama70b`, `mistral7b`, `phi`, `qwen3b`, `qwen7b`, `qwen32b`, `qwen72b`  

- `scripts/` — runnable pipelines for the entire workflow  
  - `data_prepare/`: dataset construction  
  - `inference/`: batched inference scripts  



### 📄 License

This codebase is released under Apache for academic research purposes.

### 🤝 Contributing

This is an academic research project. For questions or issues, please open a GitHub issue.

- `README.md` — project documentation


