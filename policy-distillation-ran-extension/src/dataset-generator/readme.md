# Risk Policy Dataset Generator

A comprehensive pipeline for generating paraphrased datasets from stakeholder use cases for AI risk assessment.

##  Project Structure

```
dataset-generator/
├── run_pipeline.py          # Main entry point
├── README.md                 # This file
├── datasets/                 # Input datasets
│   ├── batch_stakeholders.csv
│   ├── stakeholder_dataset_gen.py
│   └── usecases.txt
├── outputs/                  # Generated outputs
├── config/                   # Configuration files
│   └── paraphrase_prompts.json
└── pipeline/                 # Core pipeline code
    ├── pipeline.py           # Main pipeline orchestrator
    ├── processors.py         # Data processors
    ├── analyzer.py           # Analysis and export
    ├── pipeline_base.py      # Base classes
    ├── openai_client.py      # OpenAI integration
    └── utils.py              # Utility functions
```

## Quick Start

### Prerequisites
1. Python 3.8+
2. OpenAI API key
3. Required packages: `pip install openai pandas tqdm python-dotenv`

### Set up environment
```bash
export OPENAI_API_KEY="your-api-key-here"
# OR create a .env file with OPENAI_API_KEY=your-api-key
```

## 💻 Usage Examples

### 1. Test with Few Rows (Recommended for first run)
```bash
# Test with just 1 row
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/test_1row.csv --max-rows 1

# Test with first 3 rows
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/test_3rows.csv --max-rows 3

# Test specific row number
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/test_row5.csv --row-number 5
```

### Full Dataset Runs
```bash
# Full dataset with default model (gpt-4o-mini)
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/final_dataset.csv

# Use different model
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/gpt4_dataset.csv --model gpt-4o

# Without paraphrase generation (just process raw data)
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/raw_dataset.csv --no-paraphrase
```

### 3. Analysis Only
```bash
# Analyze existing dataset
python run_pipeline.py --analyze-only --input outputs/final_dataset.csv
```

## 📊 Output Format

The generated CSV includes:
- `usecase`: Original use case
- `stakeholder`: Stakeholder type  
- `paraphrase`: Generated paraphrase
- `paraphrase_type`: Type of paraphrase transformation
- `output`: Extracted output from paraphrase
- `success`: 1 for successful generation, 0 for failed
- Additional metadata columns

## Configuration

### Paraphrase Types
Edit `config/paraphrase_prompts.json` to customize:
- Addition/deletion transformations
- Semantic changes
- Syntactic modifications

### Models
You can use any OpenAI model. We used `gpt-4o-mini` 

## 🔧 Command Line Options

```bash
python run_pipeline.py [options]

Required:
  --input PATH              Input CSV file

Optional:
  --output PATH             Output CSV file (default: final_dataset.csv)
  --model MODEL             OpenAI model (default: gpt-4o-mini)
  --max-rows N              Process only first N rows
  --row-number N            Process specific row number (1-based)
  --no-paraphrase           Skip paraphrase generation
  --analyze-only            Only analyze existing dataset
  --prompts-file PATH       Custom prompts file
  --seed N                  Random seed (default: 42)
  --max-retries N           Max retry attempts (default: 2)
```


## 📝 Example Workflow

```bash
# 1. Quick test
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/test.csv --max-rows 2

# 2. Check results
cat outputs/test.csv

# 3. Full run when satisfied
python run_pipeline.py --input datasets/batch_stakeholders.csv --output outputs/final-dataset.csv

# 4. Analyze results
python run_pipeline.py --analyze-only --input outputs/final-dataset.csv
```

