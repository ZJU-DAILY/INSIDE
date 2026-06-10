# INSIDE: Internalization-aware LLM Serving In Dual-Speed Edge-Cloud Cache Evolution

> **INSIDE** is an edge-cloud collaborative inference framework that enables small language models on resource-constrained edge devices to continuously internalize knowledge through a dual-path learning mechanism, achieving near-cloud accuracy at a fraction of the cost.

---

## Project Structure

```
INSIDE/
├── codes/
│   ├── core/                        
│   │   ├── index.py                 
│   │   ├── router.py                
│   │   ├── retriever.py             
│   │   ├── assembler.py             
│   │   ├── learner.py               
│   │   ├── cloud_client.py         
│   │   ├── gemini_client.py         
│   │   ├── sql_prompt_generator.py  
│   │   └── pipeline.py             
│   │
│   ├── test/                        
│   │   ├── run_experiment.py        
│   │   ├── debug_experiment.py      
│   │   ├── generate_cloud_cache.py  
│   │   ├── generate_popqa_hotspot.py       
│   │   ├── repair_popqa_hotspot.py         
│   │   └── sql_prompt_generator.py  
│   │
│   └── utils/                       
│       ├── analyze_cloud_cache.py   
│       ├── count_cache_tokens.py    
│       ├── count_tokens.py          
│       ├── inspect_data.py          
│       ├── print_index.py           
│       ├── rejudge_prediction_dump.py  
│       └── tojsonl.py               
│
└── data/                        
   └── popqa/
        ├── test.tsv  
        └── popqa_hotspot.jsonl   
        

```

---

## Quick Start

### Step 1: Environment Setup

Make sure you have **Python 3.10+** and **CUDA** (for GPU acceleration) installed, then install the required dependencies:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers>=4.36 peft numpy spacy openai tqdm datasets
python -m spacy download en_core_web_sm
```

### Step 2: Download the Model

Download **Qwen2.5-7B-Instruct** from HuggingFace and place it under the `models/` directory.

### Step 3: Download the Datasets

Download datasets and place them under 'data/'.

### Step 4: Configure the DeepSeek API Key

Open `codes/core/cloud_client.py` and set your DeepSeek API key. 

### Step 5: Configure and Run Experiments

Open `codes/test/run_experiment.py` and adjust the experiment configuration at the top of the file:

```python
CURRENT_DATASET = "MS"              # Dataset: popqa_hotspot, MS, eli5, gsm8k, spider
TEST_DAYS = 1                       # Number of simulation days
SAMPLES_PER_DAY = 1000              # Test samples per day
INIT_INDEX_SIZE = 70000             # Initial index size from training data
```

Then run the experiment:

```bash
cd codes/test
python run_experiment.py
```

> **Note:** On first run, the system will build the cluster index from the training data, which may take a while. The built index is automatically saved to `saved_indices/` and will be reused on subsequent runs.

### Step 6: Check Results

After the experiment completes, results are stored in the `log/` directory.
