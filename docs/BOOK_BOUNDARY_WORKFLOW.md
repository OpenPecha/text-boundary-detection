# Book/Page Boundary Detection: Two Approaches

## Overview

This workflow compares two fundamentally different approaches to detecting structural boundaries in book pages:

### Approach A: Semi-Rule-Based + Semi-AI
- Uses **statistical features** (word count, punctuation, capitalization)
- Uses **RoBERTa embeddings** (semantic understanding)
- Trains **RandomForest classifier** to distinguish: title, header, body, intro, footer
- **Pros**: Fast, interpretable, low computational cost, no API needed
- **Cons**: Needs labeled training data (50-100 examples), may miss semantic subtleties

### Approach B: Fully AI-Based
- Uses **Google Gemini** to semantically understand text boundaries
- Prompt-based: "This text is a [SECTION TYPE]. Identify all such sections"
- Few-shot learning: 3-5 examples teach Gemini the pattern
- **Pros**: High accuracy, handles nuanced boundaries, learns from examples
- **Cons**: Requires API key, slower, costs API credits, needs example selection

---

## Workflow

```
┌─────────────────────────────────────────────────────────────┐
│ STEP 1: Prepare Labeled Dataset                             │
│ Create labeled book page examples (50-100 minimum)          │
└─────────────────────────────────────────────────────────────┘
                          ↓
        📁 my_book_data.csv (format below)
                          ↓
┌─────────────────────────────────────────────────────────────┐
│ STEP 2: Run Benchmark                                       │
│ Compare both approaches on same test data                   │
└─────────────────────────────────────────────────────────────┘
       ↙                                    ↘
┌──────────────────────┐      ┌──────────────────────┐
│ APPROACH A:          │      │ APPROACH B:          │
│ Semi-Rule-Based      │      │ Fully AI-Based       │
│                      │      │                      │
│ 1. Extract Features  │      │ 1. Select Few-Shot   │
│ 2. Train RandomForest│      │    Examples (3-5)    │
│ 3. Predict on test   │      │ 2. Prompt Gemini     │
│ 4. Evaluate metrics  │      │ 3. Parse responses   │
│                      │      │ 4. Evaluate metrics  │
└──────────────────────┘      └──────────────────────┘
       ↓                                    ↓
  [Results A]                          [Results B]
       ↓                                    ↓
       └─────────────────┬──────────────────┘
                         ↓
    ┌──────────────────────────────────────┐
    │ Compare Results:                     │
    │ - Accuracy per section type          │
    │ - Per-sample agreement               │
    │ - Speed comparison                   │
    │ - Cost analysis                      │
    │ - Recommendation for your use case   │
    └──────────────────────────────────────┘
```

---

## Data Format

### Input: `my_book_data.csv`
```csv
text,section_type,source,page_number
"CHAPTER 5: THE DISCOVERY",title,book1.pdf,42
"Historical Background",header,book1.pdf,42
"The ancient library contained thousands of...",body,book1.pdf,42
"This section examines the archaeological findings",intro,book1.pdf,42
"Page 42 | Archives.org | 2024",footer,book1.pdf,42
```

**Columns:**
- `text`: The text segment (sentence or paragraph)
- `section_type`: One of: `title`, `header`, `body`, `intro`, `footer`, `sidebar`, etc.
- `source`: (optional) Which book/page it came from
- `page_number`: (optional) For tracking

### Output: `benchmark_results.csv`
```csv
approach,section_type,accuracy,precision,recall,f1_score,samples_tested
Semi-Rule-Based,title,0.92,0.89,0.95,0.92,47
Semi-Rule-Based,header,0.85,0.82,0.88,0.85,52
Fully-AI-Based,title,0.96,0.94,0.98,0.96,47
Fully-AI-Based,header,0.91,0.90,0.92,0.91,52
```

---

## Execution Commands

### 1. TRAIN & EVALUATE BOTH APPROACHES
```bash
# Fast evaluation (both approaches, default settings)
python book_boundary_benchmark.py --csv my_book_data.csv --output results.csv

# With visualization
python book_boundary_benchmark.py --csv my_book_data.csv --visualize --output results.csv

# Gemini included (requires GOOGLE_API_KEY)
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv my_book_data.csv --approaches all
```

### 2. EVALUATE ONLY APPROACH A (faster, no API needed)
```bash
python book_boundary_benchmark.py --csv my_book_data.csv --approaches semi-ai
```

### 3. EVALUATE ONLY APPROACH B (requires API key)
```bash
GOOGLE_API_KEY=xxx python book_boundary_benchmark.py --csv my_book_data.csv --approaches fully-ai
```

### 4. ANALYZE RESULTS
```bash
python analyze_boundary_results.py --results results.csv --detailed
```

### 5. SAMPLE PREDICTIONS (Debug: see what each method predicted)
```bash
python show_sample_predictions.py --csv my_book_data.csv --n-samples 10
```

---

## Expected Results

Both approaches should achieve **80-95% accuracy** on book boundary detection:

| Aspect | Semi-Rule-Based | Fully-AI-Based |
|--------|-----------------|----------------|
| **Accuracy** | 85-90% | 90-95% |
| **Speed** | Fast (1-2 sec) | Slow (10-30 sec) |
| **Cost** | Free | $$ (API calls) |
| **Training Data** | 50-100 examples | 3-5 examples |
| **Setup Time** | 5 minutes | 5 minutes |
| **Best For** | Production, cost-sensitive | Research, highest accuracy |

---

## Step-by-Step: How to Build Your Dataset

### Phase 1: Select Books
- Choose 5-10 diverse books (different genres, eras, styles)
- Can use Project Gutenberg (free, public domain)
- Extract first 20-30 pages from each

### Phase 2: Manual Annotation (Fastest)
For each page, identify and label:
1. **Title**: "CHAPTER 5", "BOOK II", "SECTION 3"
2. **Header**: Subtitles, subsection headings
3. **Body**: Main prose/content
4. **Intro**: Opening sentences that frame the section
5. **Footer**: Page numbers, citations, source info

**Tools:**
- Use Python script (provided below) to help format manually labeled text
- Or use annotation tool like Prodigy, Label Studio (if you have 1000+ examples)

### Phase 3: Format as CSV
```python
# Example script to format your data
import pandas as pd

data = [
    ("CHAPTER 5: THE DISCOVERY", "title", "book1.pdf"),
    ("Historical Background", "header", "book1.pdf"),
    ("The explorer moved carefully through...", "body", "book1.pdf"),
    ("This section examines...", "intro", "book1.pdf"),
    ("Page 42 | Archives.org", "footer", "book1.pdf"),
]

df = pd.DataFrame(data, columns=['text', 'section_type', 'source'])
df.to_csv('my_book_data.csv', index=False)
```

### Phase 4: Start Small, Iterate
1. Annotate 50-100 examples (1-2 hours)
2. Run benchmark to see initial results
3. Analyze failures: Which section types are hardest?
4. Add more examples for failing categories
5. Re-run benchmark to validate improvement

---

## Implementation Details

### Approach A: Semi-Rule-Based + Semi-AI

**Algorithm:**
1. **Feature Extraction** (from each text segment):
   - `word_count` - Total words
   - `sentence_count` - Number of sentences
   - `avg_sentence_length` - Words/sentence ratio
   - `uppercase_ratio` - Proportion of uppercase letters
   - `punctuation_ratio` - Proportion of punctuation marks
   - `digit_ratio` - Proportion of digits
   - `embedding_variance` - Variance in RoBERTa embeddings
   - `embedding_magnitude` - L2 norm of embeddings

2. **Training** (on labeled examples):
   - Compute features for each example
   - Normalize features (StandardScaler)
   - Train RandomForest classifier (100 trees, max_depth=10)
   - Store trained model for inference

3. **Prediction** (on test text):
   - Extract same 8 features
   - Use trained RF to predict section type
   - Output: predicted class + confidence score

**Key Files:**
- `detection_methods.py`: `extract_statistical_features()`, `train_random_forest_boundary()`
- Implementation already exists in `book_classifier_example.py`

---

### Approach B: Fully AI-Based

**Algorithm:**
1. **Few-Shot Example Selection**:
   - Pick 3-5 representative examples from training data
   - Ensure diversity: different section types, different writing styles
   - Store as system prompt

2. **Prompt Construction**:
   ```
   SYSTEM: "You are an expert at identifying text boundaries in books.
   Given a text segment, classify it as: title, header, body, intro, or footer.

   EXAMPLES:
   [Title example from training data]
   [Header example from training data]
   [Body example from training data]
   [etc.]

   USER: [Test segment]
   RESPOND: Only one word: title/header/body/intro/footer"
   ```

3. **Gemini Inference**:
   - Send prompt to Gemini API
   - Parse response (single word)
   - Return: predicted class + confidence (model probability)

4. **Prediction** (on test text):
   - For each test segment, query Gemini
   - Collect predictions
   - Evaluate against ground truth

**Key Files:**
- `gemini_boundary_detector.py`: `predict_boundary_gemini_book()`
- Modified from existing `gemini_boundary_detector.py` (currently designed for RoFT task)

---

## Metrics

Both approaches evaluated with same metrics:

1. **Per-Class Accuracy**: Accuracy for each section type
2. **Weighted Accuracy**: Accuracy weighted by class frequency
3. **Precision/Recall/F1**: Standard classification metrics
4. **Confusion Matrix**: Show which classes are confused
5. **Speed**: Time to evaluate (seconds)
6. **Cost**: Estimated API cost for Approach B

---

## File Structure (After Implementation)

```
📁 ai_boundary_detection/
│
├── BOOK_BOUNDARY_WORKFLOW.md        ← This document
├── book_boundary_benchmark.py       ← Main evaluation (REFACTORED)
├── detection_methods.py             ← Approach A implementation
├── gemini_book_detector.py          ← Approach B implementation (NEW)
│
├── 📁 labeled_data/
│   ├── my_book_data.csv             ← YOUR labeled dataset
│   └── example_book_data.csv        ← Example 25-sample dataset
│
├── 📁 results/
│   ├── benchmark_results.csv        ← Comparison results
│   ├── detailed_predictions.csv     ← Per-sample predictions
│   └── comparison_visualization.png ← Visual comparison
│
├── book_classifier_example.py       ← Reference: Approach A template
├── book_boundary_detection_example.py ← Reference: Rule-based template
│
└── (legacy RoFT files - ignore for this task)
```

---

## Next Steps

1. **Create 25-50 labeled examples** from your books
2. **Save as `my_book_data.csv`** (format shown above)
3. **Run**: `python book_boundary_benchmark.py --csv my_book_data.csv`
4. **Compare results** and decide which approach to use
5. **(Optional) Scale to 100+ examples** for production accuracy

---

## FAQ

**Q: How many labeled examples do I need?**
A: Minimum 50 for Approach A to be reliable. Start with 25 to test the workflow.

**Q: Can I use both approaches together?**
A: Yes! You could ensemble them: average their predictions. Not implemented yet but easy to add.

**Q: What if I don't have an API key?**
A: Use Approach A only (Semi-Rule-Based). It's free and often >85% accurate.

**Q: Can I add more section types (beyond title/header/body/intro/footer)?**
A: Yes! Just add more categories to `section_type` column in CSV. Both approaches support arbitrary categories.

**Q: How do I improve accuracy?**
A: Add more labeled examples, especially for categories that fail. Rerun benchmark to see improvement.

**Q: Which approach is faster?**
A: Approach A (Semi-Rule-Based): < 1 second per sample. Approach B (Fully-AI): 5-20 seconds per sample.
