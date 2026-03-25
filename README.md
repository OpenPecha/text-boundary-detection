# Text Boundary Detection

Detect structural boundaries in documents (title, header, body, footer, intro, etc.) using machine learning or AI models.

## Three Approaches

| Approach | Method | Speed | Accuracy | Cost | API |
|----------|--------|-------|----------|------|-----|
| **semi-ai** | RandomForest ML | 1 sec | 85-90% | Free | ❌ |
| **gemini** | Google Gemini | 10-15 sec | 90-95% | $0.001/sample | ✅ |
| **claude** | Claude AI | 5-10 sec | 90-95% | $0.001-0.002/sample | ✅ |

---

## Quick Start

### 0. Setup Windows Terminal Environment

**Step 1: Open Windows Terminal**
- Press `Win + X` and select "Terminal" (Admin)
- Or search "Windows Terminal" in Start menu and run as Administrator

**Step 2: Check Python Version (Must be 3.10 or above)**
```bash
python --version
```
If you see Python 3.10 or higher, continue to Step 3.

If you have multiple Python versions, find Python 3.10+:
```bash
# Check for specific Python versions
py -3.10 --version
py -3.11 --version
py -3.12 --version
```

**Step 3: Navigate to Project Directory**
```bash
cd C:\Users\YOUR_USERNAME\text-boundary-detection
```
Replace `YOUR_USERNAME` with your actual Windows username.

**Step 4: Create Virtual Environment with Python 3.10+**

If your default Python is 3.10 or above:
```bash
python -m venv venv
```

If you need to specify a specific Python version:
```bash
# Using Python 3.10
py -3.10 -m venv venv

# Or Python 3.11
py -3.11 -m venv venv

# Or Python 3.12
py -3.12 -m venv venv
```

This creates a `venv` folder in your project directory with Python 3.10+.

**Step 5: Activate Virtual Environment**
```bash
# For Windows PowerShell
venv\Scripts\Activate.ps1

# For Windows CMD (Command Prompt)
venv\Scripts\activate.bat

# For Git Bash
source venv/Scripts/activate
```

You'll know it's activated when you see `(venv)` at the start of your terminal prompt.

**Step 6: Verify Python and Pip (Check Version)**
```bash
python --version
pip --version
```

**Important:** Verify that the Python version shown is 3.10 or above. If it's not, you may have the wrong Python in your PATH or venv wasn't created correctly.

---

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Example Data

```bash
python src/create_book_dataset_example.py
```

This creates:
- `data/example_book_data.csv` - 30 labeled examples
- `data/my_book_data_template.csv` - Template for your data

### 3. Run Benchmark

**semi-ai (ML - No API needed):**
```bash
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai
```

**claude (Claude AI only):**
```bash
export ANTHROPIC_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches claude
```

**gemini (Gemini only):**
```bash
export GOOGLE_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches gemini
```

**semi-ai-claude (Approach A + Claude):**
```bash
export ANTHROPIC_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai-claude
```

**semi-ai-gemini (Approach A + Gemini):**
```bash
export GOOGLE_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai-gemini
```

**gemini-claude (Gemini + Claude):**
```bash
export ANTHROPIC_API_KEY="your-key-here"
export GOOGLE_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches gemini-claude
```

**all (All three approaches):**
```bash
export ANTHROPIC_API_KEY="your-key-here"
export GOOGLE_API_KEY="your-key-here"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches all
```

---

## Command Options

```bash
python src/book_boundary_benchmark.py \
  --csv data/example_book_data.csv \
  --approaches {semi-ai, claude, gemini, semi-ai-claude, semi-ai-gemini, gemini-claude, all} \
  --claude-key YOUR_KEY \
  --gemini-key YOUR_KEY \
  --output-csv results.csv
```

**Approaches:**
- `semi-ai` - ML-based (no API needed)
- `claude` - Claude AI only
- `gemini` - Gemini AI only
- `semi-ai-claude` - ML + Claude
- `semi-ai-gemini` - ML + Gemini
- `gemini-claude` - Gemini + Claude
- `all` - ML + Gemini + Claude

---

## Data Format

Create a CSV with columns: `text`, `section_type`, `source` (optional), `page` (optional)

```csv
text,section_type,source,page
"CHAPTER 5: THE DISCOVERY",title,book.pdf,42
"Historical Background",header,book.pdf,42
"The explorer moved carefully through the ruins...",body,book.pdf,42
"This section examines the evidence.",intro,book.pdf,42
"Page 42 | Archives.org | 2024",footer,book.pdf,42
```

**Section Types:** title, header, body, intro, footer, sidebar, etc.

---

## Using Your Own Data

1. **Prepare CSV** with 50+ labeled examples
2. **Save as** `data/my_book_data.csv`
3. **Run benchmark:**
   ```bash
   python src/book_boundary_benchmark.py --csv data/my_book_data.csv --approaches semi-ai
   ```

---

## Setting API Keys

### Claude (Anthropic)

**Get key:** https://console.anthropic.com/

**Set key:**
```bash
# Linux/Mac
export ANTHROPIC_API_KEY="sk-ant-..."

# Windows CMD
set ANTHROPIC_API_KEY=sk-ant-...

# Windows PowerShell
$env:ANTHROPIC_API_KEY="sk-ant-..."
```

**Verify:** Test with Claude by running benchmark with `--approaches claude`

### Gemini (Google)

**Get key:** https://aistudio.google.com/

**Set key:**
```bash
# Linux/Mac
export GOOGLE_API_KEY="AIza..."

# Windows CMD
set GOOGLE_API_KEY=AIza...

# Windows PowerShell
$env:GOOGLE_API_KEY="AIza..."
```

---

## Project Structure

```
text-boundary-detection/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
│
├── src/
│   ├── book_boundary_benchmark.py # Main script
│   ├── detection_methods.py       # Approach A (ML)
│   ├── claude_boundary_detector.py # Approach C (Claude)
│   ├── gemini_boundary_detector.py # Approach B (Gemini)
│   └── create_book_dataset_example.py # Generate example data
│
└── data/
    ├── example_book_data.csv      # Example (30 samples)
    └── my_book_data_template.csv  # Template for your data
```

---

## Results Example

```
[OK] semi-ai Results:
  Accuracy: 1.000
  Precision: 1.000
  Recall: 1.000
  F1: 1.000

[OK] claude Results:
  Accuracy: 0.950
  Precision: 0.955
  Recall: 0.950
  F1: 0.952
```

---

## Features - semi-ai Approach

**10 Features Used:**
1. word_count - Total words
2. sentence_count - Number of sentences
3. avg_sentence_length - Average words per sentence
4. uppercase_ratio - Proportion of uppercase letters
5. punctuation_ratio - Proportion of punctuation
6. digit_ratio - Proportion of digits
7. embedding_variance - Variance in text embeddings
8. embedding_magnitude - L2 norm of embeddings
9. phd_score - Persistence Homology Dimension (complexity)
10. mle_score - Maximum Likelihood Estimation (dimension)

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: torch` | Run `pip install -r requirements.txt` |
| `API key not found` | Set environment variable (see above) |
| `Model not found (404)` | Check API key, verify model access |
| `No GOOGLE_API_KEY` | Skip Gemini or set key (approach will skip gracefully) |

### Windows Terminal Issues

| Issue | Solution |
|-------|----------|
| `venv\Scripts\Activate.ps1` not found | Check the venv folder exists: `dir venv` |
| `cannot be loaded because running scripts is disabled` | Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `'python' is not recognized` | Python not in PATH. Reinstall Python and check "Add Python to PATH" during installation |
| `pip: command not found` | Ensure venv is activated - check for `(venv)` at terminal prompt |
| Wrong Python version running | Check: `python --version` after activating venv |
| Mixing global and venv packages | Always activate venv first before running pip install |

**To deactivate virtual environment:**
```bash
deactivate
```

---

## Requirements

- Python 3.8+
- 4GB RAM minimum
- ~5GB disk space
- Internet connection (for pip install and APIs)

---

## Next Steps

1. ✅ Install requirements: `pip install -r requirements.txt`
2. ✅ Generate example data: `python src/create_book_dataset_example.py`
3. ✅ Run first test: `python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai`
4. 📝 Create your dataset: `data/my_book_data.csv` (50+ examples)
5. 🧪 Test approaches: `python src/book_boundary_benchmark.py --csv data/my_book_data.csv --approaches all --output-csv results.csv`
6. 📊 Analyze results in results.csv

---

## Performance

**Typical Results on 50-sample Dataset:**

| Metric | semi-ai | gemini | claude |
|--------|---------|--------|--------|
| Accuracy | 85-90% | 90-95% | 90-95% |
| Speed | 1 sec | 10-15 sec | 5-10 sec |
| Cost | Free | ~$0.05/100 | ~$0.10-0.15/100 |

---

## Best Practices

1. **Start with semi-ai** (no API, fast)
2. **Test on example data** first
3. **Create 50+ labeled examples** for best results
4. **Compare all approaches** on your data
5. **Choose based on your needs:**
   - Speed? Use semi-ai
   - Accuracy? Use gemini or claude
   - Cost? Use semi-ai or gemini

---

## Common Commands

```bash
# Generate example data (first time only)
python src/create_book_dataset_example.py

# Quick test on example data (ML only, no API)
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai

# Test Claude approach
export ANTHROPIC_API_KEY="your-key"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches claude

# Test Gemini approach
export GOOGLE_API_KEY="your-key"
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches gemini

# Test all approaches with your data
export ANTHROPIC_API_KEY="your-key"
export GOOGLE_API_KEY="your-key"
python src/book_boundary_benchmark.py --csv data/my_book_data.csv --approaches all --output-csv results.csv

# See all options
python src/book_boundary_benchmark.py --help
```

---

## Complete Windows Terminal Workflow

**First Time Setup (One-time only):**

```bash
# 1. Open Windows Terminal as Administrator (Win + X, select Terminal)

# 2. Navigate to project directory
cd C:\Users\YOUR_USERNAME\text-boundary-detection

# 3. Create virtual environment
python -m venv venv

# 4. Activate virtual environment (choose one based on your shell)
# For PowerShell:
venv\Scripts\Activate.ps1

# For Command Prompt:
venv\Scripts\activate.bat

# 5. Install dependencies (do this once)
pip install -r requirements.txt

# 6. Verify installation
python -c "import torch; print('PyTorch OK')"
python -c "import pandas; print('Pandas OK')"
```

**Running the Project (Every time):**

```bash
# 1. Open Windows Terminal
# 2. Navigate to project
cd C:\Users\YOUR_USERNAME\text-boundary-detection

# 3. Activate venv (you'll see (venv) in your prompt)
venv\Scripts\Activate.ps1

# 4. Generate example data (first time only)
python src/create_book_dataset_example.py

# 5. Run benchmark with your approach choice
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai

# 6. When done, deactivate (optional)
deactivate
```

**With API Keys (for Claude/Gemini):**

```bash
# 1. Activate venv first
venv\Scripts\Activate.ps1

# 2. Set API key (for current session only)
$env:ANTHROPIC_API_KEY="your-claude-api-key"
$env:GOOGLE_API_KEY="your-gemini-api-key"

# 3. Run with API-based approach
python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches claude

# 4. Check if key is set
echo $env:ANTHROPIC_API_KEY
```

---

## Support

For issues:
1. Check Python version: `python --version`
2. Check dependencies: `pip list`
3. Verify API keys are set correctly
4. Check CSV format matches example
5. Review example results on provided data first

---

**Ready to use!** Start with: `python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai`
