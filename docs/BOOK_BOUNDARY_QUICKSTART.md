# Quick Start: Book/Page Boundary Detection

Compare 2 approaches:
- **Approach A**: Semi-Rule-Based + Semi-AI (fast, free, interpretable)
- **Approach B**: Fully AI-Based with Gemini (slower, more accurate, requires API key)

## 5-Minute Setup

### 1. Generate Example Data
```bash
python create_book_dataset_example.py
```

This creates:
- `example_book_data.csv` — 25 labeled examples (reference)
- `my_book_data_template.csv` — Template for your own data

### 2. Run Benchmark on Example Data
```bash
# Compare both approaches on example data (fast, no API needed)
python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai

# Or run both (requires GOOGLE_API_KEY for Approach B)
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv example_book_data.csv
```

**Expected output:**
```
COMPARISON: APPROACH A vs APPROACH B
==========================================
Approach                     Accuracy  Precision  Recall  F1     Samples
Semi-Rule-Based + Semi-AI    0.840     0.835      0.840   0.837  21
Fully-AI-Based (Gemini)      0.857     0.854      0.857   0.855  21
```

### 3. Create Your Own Dataset

**Option A: Quick (1-2 hours)**
- Take 30 pages from one book
- Manually label each text segment as: title, header, body, intro, footer
- Create CSV with columns: `text`, `section_type`

**Option B: Thorough (3-5 hours)**
- Take 30 pages from 5 different books (diverse genres)
- Label each
- Merge into one CSV

**CSV Format:**
```csv
text,section_type,source,page
"CHAPTER 5: THE DISCOVERY",title,book1.pdf,42
"Historical Background",header,book1.pdf,42
"The explorer moved carefully through...",body,book1.pdf,42
"This section examines...",intro,book1.pdf,42
"Page 42 | Archives.org | 2024",footer,book1.pdf,42
```

### 4. Run Benchmark on Your Data
```bash
# Semi-AI approach only (fast, no API needed)
python book_boundary_benchmark.py --csv my_book_data.csv --approaches semi-ai

# Both approaches (requires GOOGLE_API_KEY)
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv my_book_data.csv

# Save detailed results
python book_boundary_benchmark.py --csv my_book_data.csv --output-csv results.csv
```

---

## Understanding Results

### Accuracy
- **Approach A**: Usually 80-90% (good for production)
- **Approach B**: Usually 85-95% (best accuracy, costs API calls)

### Per-Approach Differences

| Metric | Approach A | Approach B |
|--------|-----------|-----------|
| **Speed** | ~1 sec/sample | ~5-10 sec/sample |
| **Cost** | Free | $ (API calls) |
| **Setup** | 5 min | 5 min |
| **Training Data** | 50+ examples | 3-5 examples |
| **Best For** | Production, cost-sensitive | Research, max accuracy |

---

## Common Tasks

### See Example Predictions
```bash
python book_boundary_benchmark.py --csv my_book_data.csv --output results.csv
# Open results.csv to see what each approach predicted
```

### Focus on One Approach
```bash
# Only Approach A (Semi-Rule-Based)
python book_boundary_benchmark.py --csv my_book_data.csv --approaches semi-ai

# Only Approach B (Gemini)
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv my_book_data.csv --approaches fully-ai
```

### Add More Section Types
Modify your CSV to include more than just title/header/body/intro/footer:
```csv
text,section_type
"SIDEBAR TEXT HERE",sidebar
"FOOTNOTE TEXT",footnote
"CAPTION: Figure 1",caption
```

Both approaches automatically support any section types in your data.

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"
```bash
pip install torch transformers
```

### "ModuleNotFoundError: No module named 'google.generativeai'"
Gemini (Approach B) is optional. Either:
1. Install it: `pip install google-generativeai`
2. Skip it: Use `--approaches semi-ai` instead

### "APIError: Invalid API key"
```bash
export GOOGLE_API_KEY="your-actual-api-key"
python book_boundary_benchmark.py --csv my_book_data.csv
```

### "No module named 'detection_methods'"
Make sure you're running from the project directory:
```bash
cd C:\Users\GANGA GYATSO\Documents\work\ai_boundary_detection
python book_boundary_benchmark.py --csv my_book_data.csv
```

---

## Next Steps

1. ✅ Run `python create_book_dataset_example.py`
2. ✅ Run benchmark on example data
3. 📝 Create your own labeled dataset (30-50 examples)
4. 📊 Run benchmark on your data
5. 📈 Compare results and decide which approach to use

---

## Full Documentation

See `BOOK_BOUNDARY_WORKFLOW.md` for:
- Detailed algorithm explanations
- How to build larger datasets
- How to integrate results into production
- Advanced customization

---

## Quick Command Cheat Sheet

```bash
# Generate example data
python create_book_dataset_example.py

# Test on example data (Approach A only)
python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai

# Test on your data (both approaches)
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv my_book_data.csv

# Save detailed results
python book_boundary_benchmark.py --csv my_book_data.csv --output results.csv --approaches semi-ai

# See all options
python book_boundary_benchmark.py --help
```

That's it! 🚀
