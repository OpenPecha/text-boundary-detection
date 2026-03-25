# Book/Page Boundary Detection - Implementation Guide

This guide shows you how to adapt the RoFT project's techniques for detecting structural boundaries in books/pages (title, header, footer, body, intro).

## Files Created

### 1. `book_boundary_detection_example.py` (Recommended Starting Point)
**What it does:** Comprehensive example with all techniques in one script.

**Key functions:**
- `calculate_phd()` - Compute intrinsic dimension of embeddings
- `sliding_window_phd()` - Apply sliding window to find where text characteristics change
- `extract_features()` - Extract statistical features from text
- `classify_section()` - Rule-based section classification
- `detect_boundaries()` - Full pipeline to find boundaries

**Usage:**
```bash
python book_boundary_detection_example.py
```

**Output:** Shows extracted features and detected boundaries on example text.

---

### 2. `book_boundary_detection_tutorial.ipynb` (Learning & Visualization)
**What it does:** Step-by-step tutorial with explanations and visualizations.

**Sections:**
1. Extract embeddings from text
2. Calculate intrinsic dimension (PHD)
3. Sliding window detection
4. Feature extraction
5. Boundary detection pipeline
6. Visualization of results

**Usage:**
```bash
jupyter notebook book_boundary_detection_tutorial.ipynb
```

**Best for:** Understanding HOW and WHY each technique works. Great for interactive exploration.

---

### 3. `book_classifier_example.py` (Full ML Pipeline)
**What it does:** Train a RandomForest classifier to distinguish section types.

**Key functions:**
- `train_section_classifier()` - Train classifier on labeled examples
- `predict_section_type()` - Predict section type of new text
- `detect_boundaries_with_classifier()` - Find boundaries in full page

**Usage:**
```bash
python book_classifier_example.py
```

**Output:** Shows training accuracy and predictions on new text.

---

## Quick Start: Which File Should You Use?

### If you want to...

**Understand the concepts:**
→ Use `book_boundary_detection_tutorial.ipynb`

**Run a quick demo:**
→ Use `book_boundary_detection_example.py`

**Train a custom classifier:**
→ Use `book_classifier_example.py` as a template, then modify with your own training data

---

## Techniques Explained

### Technique 1: Intrinsic Dimension (PHD)

**Idea:** Different text types have different embedding patterns.

```
Title: "CHAPTER 5"
  → Few tokens
  → All formal/structured
  → Low PHD (simple pattern)

Body: "The ancient library contained millions of manuscripts..."
  → Many tokens
  → Varied vocabulary and structure
  → High PHD (complex pattern)
```

**How to use:**
```python
embeddings = get_embeddings(text)
phd = calculate_phd(embeddings)
# Higher PHD = body-like text
# Lower PHD = title/header/footer-like text
```

---

### Technique 2: Sliding Window

**Idea:** Move a window across the text and track metrics like PHD, embedding variance, etc.

```
[TITLE]|body starts here|more body|footer starts|[FOOTER]
   ↑          ↑              ↑            ↑
Drops when  Rises when   Drops when
 in title   in body      in footer
```

**How to use:**
```python
phd_scores, positions = sliding_window_phd(text, window_size=50)
# Peaks and valleys reveal boundaries
```

---

### Technique 3: Feature-Based Classification

**Extract 8 features:**
1. `word_count` - Total words
2. `sentence_count` - Number of sentences
3. `avg_sentence_length` - Average words per sentence
4. `uppercase_ratio` - Proportion of uppercase letters
5. `punctuation_ratio` - Proportion of punctuation
6. `digit_ratio` - Proportion of digits
7. `embedding_variance` - Variance in sentence embeddings
8. `embedding_magnitude` - Average embedding vector length

**Train a classifier (Random Forest, SVM, etc.) to distinguish section types.**

---

## Adapting to Your Dataset

### Step 1: Prepare Training Data

Create a CSV with your labeled examples:

```csv
text,section_type
"CHAPTER 5: THE ANCIENT RUINS",title
"Historical Background",header
"The explorer moved carefully...",body
"This section examines...",intro
"Page 42 | Archives.org | 2024",footer
```

### Step 2: Extract Features

```python
training_data = pd.read_csv("my_training_data.csv")
X = []
y = []

for _, row in training_data.iterrows():
    features = extract_features(row['text'])
    X.append(list(features.values()))
    y.append(row['section_type'])

X = np.array(X)
y = np.array(y)
```

### Step 3: Train Classifier

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

clf = RandomForestClassifier(n_estimators=100)
clf.fit(X_scaled, y)

# Test
accuracy = clf.score(X_scaled, y)
print(f"Accuracy: {accuracy}")
```

### Step 4: Detect Boundaries

```python
def predict_full_page(clf, scaler, full_text):
    sentences = [s.strip() for s in full_text.split('.') if len(s.strip()) > 10]

    predictions = []
    for sent in sentences:
        features = extract_features(sent)
        X = np.array([list(features.values())])
        X_scaled = scaler.transform(X)
        pred = clf.predict(X_scaled)[0]
        predictions.append(pred)

    # Find boundaries (where prediction changes)
    boundaries = []
    for i in range(1, len(predictions)):
        if predictions[i] != predictions[i-1]:
            boundaries.append(i)

    return predictions, boundaries
```

---

## Tips for Better Results

### 1. Use More Training Data
- Start with 5-10 examples per section type
- Aim for 50+ examples per type for robust classifier

### 2. Combine Multiple Signals
```python
# Don't just use PHD
# Combine: PHD + embeddings + simple features + position

score = (
    0.3 * phd_score +
    0.3 * embedding_variance +
    0.2 * length_heuristic +
    0.2 * position_prior  # e.g., title is usually early
)
```

### 3. Add Position Priors
```python
# Title: usually at position 0-10% of page
# Header: usually at position 5-20% of page
# Body: usually at position 20-80% of page
# Footer: usually at position 80-100% of page

def apply_position_prior(pred, position_ratio):
    if pred == 'title' and position_ratio > 0.2:
        return 'header'  # Unlikely to be title here
    return pred
```

### 4. Handle Edge Cases
```python
# Very short text might be ambiguous
if len(text.split()) < 10:
    return 'uncertain'

# Very long sections are usually body
if len(text.split()) > 1000:
    return 'body'
```

---

## Comparison: RoFT Project vs Your Project

| Aspect | RoFT (Human vs AI) | Your Project (Structure) |
|--------|-------------------|--------------------------|
| **Task** | Detect boundary between human and AI text | Detect boundaries between sections |
| **Key Signal** | Writing style changes | Text type/structure changes |
| **Best Technique** | Perplexity, NLL scores | Embeddings, PHD, length heuristics |
| **Training Data** | Text pairs with boundary labels | Labeled text chunks by section type |
| **Metric** | Distance to boundary | Accuracy of section classification |

---

## Next Steps

1. **Create your labeled dataset** - Collect 30-50 examples of each section type
2. **Extract features** - Run the feature extraction on all examples
3. **Train classifier** - Use `book_classifier_example.py` as a template
4. **Evaluate** - Test on held-out pages
5. **Iterate** - Adjust features, try different classifiers, add domain-specific heuristics

---

## Troubleshooting

### Problem: Low accuracy

**Solutions:**
- Add more training data (especially for underrepresented section types)
- Add more features (check feature importance with `clf.feature_importances_`)
- Try different classifiers (SVM, Gradient Boosting)
- Add domain-specific features (e.g., number of page numbers in footer)

### Problem: Slow inference

**Solutions:**
- Use smaller embedding model (`distilbert-base-uncased`)
- Cache embeddings instead of recalculating
- Use faster tokenization with `fast=True`
- Process in batches

### Problem: Errors with embeddings

**Solutions:**
- Handle very short text (< 5 tokens) separately
- Truncate very long text to max_length=512
- Add try-except blocks around embedding extraction

---

## References

- **RoFT Paper:** [AI-generated text boundary detection with RoFT](https://arxiv.org/abs/2311.08349)
- **RoBERTa:** [Robustly Optimized BERT Pretraining](https://arxiv.org/abs/1907.11692)
- **Intrinsic Dimension:** [Estimating Intrinsic Dimension with Persistent Homology](https://arxiv.org/abs/1906.12697)

---

## Questions?

Refer to the notebook (`book_boundary_detection_tutorial.ipynb`) for detailed explanations and visualizations of each technique.
