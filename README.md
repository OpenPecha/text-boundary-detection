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

## Support

For issues:
1. Check Python version: `python --version`
2. Check dependencies: `pip list`
3. Verify API keys are set correctly
4. Check CSV format matches example
5. Review example results on provided data first

---

**Ready to use!** Start with: `python src/book_boundary_benchmark.py --csv data/example_book_data.csv --approaches semi-ai`
