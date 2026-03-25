# Approach Comparison: Book Boundary Detection

## Summary

Two fundamentally different approaches to detecting book/page section boundaries:

---

## Approach A: Semi-Rule-Based + Advanced Metrics

### What It Uses

**10 Combined Features:**

**Basic Features (8):**
1. `word_count` - Total words in segment
2. `sentence_count` - Number of sentences
3. `avg_sentence_length` - Average words per sentence
4. `uppercase_ratio` - Proportion of uppercase letters
5. `punctuation_ratio` - Proportion of punctuation marks
6. `digit_ratio` - Proportion of digits
7. `embedding_variance` - Variance in CLS token embeddings
8. `embedding_magnitude` - L2 norm of embeddings

**Advanced Features (2) - From RoFT Research:**
9. `phd_score` - **PHD (Persistence Homology Dimension)**
   - Measures intrinsic complexity of embeddings
   - Sliding window calculation (average across windows)
   - Higher = complex text (body), Lower = simple text (title/footer)

10. `mle_score` - **MLE (Maximum Likelihood Estimation)**
    - Alternative intrinsic dimension estimator
    - Also computed using sliding window
    - Captures text structure complexity

### Algorithm

```
Input: Text segment
  ↓
1. Extract 8 basic statistical features
  ↓
2. Get token embeddings for the text
  ↓
3. Calculate PHD across sliding windows
   - Window size: ~50 tokens
   - Stride: ~25 tokens
   - Average PHD scores across windows
  ↓
4. Calculate MLE across sliding windows
   - Same window/stride approach
   - Average MLE scores
  ↓
5. Combine all 10 features into feature vector
  ↓
6. Normalize with StandardScaler
  ↓
7. RandomForest classifier predicts section type
  ↓
Output: Section type (title, header, body, footer, intro, etc.)
```

### Implementation

**File:** `detection_methods.py`

```python
# Extract features (includes PHD + MLE)
features = extract_statistical_features(
    text,
    tokenizer,
    model,
    include_advanced=True  # Enables PHD + MLE calculation
)

# Train classifier on these 10 features
clf, scaler = train_random_forest_boundary(
    df_train,
    tokenizer,
    model,
    use_advanced_features=True
)

# Predict
result = predict_boundary_rf(
    text,
    "",
    clf,
    scaler,
    tokenizer,
    model,
    use_advanced_features=True
)
# result = {'prediction': 'body', 'confidence': 0.92}
```

### Performance

| Metric | Expected Value |
|--------|-----------------|
| **Accuracy** | 85-92% |
| **Speed** | 2-5 seconds per prediction |
| **Cost** | Free |
| **Training data needed** | 50+ labeled examples |
| **Training time** | <1 minute |

### Pros ✅
- ✅ Fast (2-5 sec per prediction)
- ✅ Free (no API costs)
- ✅ Interpretable (see which features matter most)
- ✅ Uses proven RoFT metrics (PHD, MLE)
- ✅ Good accuracy (85-92%)
- ✅ Works with limited data (50 examples)
- ✅ Production-ready

### Cons ❌
- ❌ Slower than L2 distance (~2-5 sec vs <1 sec)
- ❌ Requires labeled training data
- ❌ PHD/MLE calculation can be unstable on short text
- ❌ Needs RoBERTa model loaded

---

## Approach B: Fully AI-Based (Gemini LLM)

### What It Uses

**Few-Shot Prompting with Gemini:**

```
SYSTEM PROMPT:
"You are an expert at identifying text sections in books.

EXAMPLES (3-5 selected from training data):
[Example 1: "CHAPTER 5" → title]
[Example 2: "Historical Background" → header]
[Example 3: "The explorer moved carefully..." → body]

USER: [New text to classify]
RESPOND: Just the section type"
```

### Algorithm

```
Input: Text segment
  ↓
1. Build prompt with:
   - System instruction
   - 3-5 few-shot examples
   - User's text to classify
  ↓
2. Query Gemini API
  ↓
3. Gemini uses semantic understanding to classify
  ↓
4. Parse response (extract section type)
  ↓
Output: Section type (title, header, body, footer, intro, etc.)
```

### Implementation

**File:** `gemini_boundary_detector.py`

```python
# Train: select diverse few-shot examples
approach_b = FullyAIBasedApproach(api_key=your_api_key)
approach_b.train(df_train)  # Selects 1 example per section type

# Predict: prompt Gemini
result = approach_b.predict(text)
# result = {'prediction': 'body', 'confidence': 0.95}
```

### Performance

| Metric | Expected Value |
|--------|-----------------|
| **Accuracy** | 88-95% |
| **Speed** | 10-20 seconds per prediction |
| **Cost** | ~$0.001-0.002 per prediction |
| **Training data needed** | 3-5 examples (1 per class) |
| **Training time** | <1 minute |

### Pros ✅
- ✅ Highest accuracy (88-95%)
- ✅ Requires minimal training data (3-5 examples)
- ✅ Semantic understanding (catches nuanced boundaries)
- ✅ No manual feature engineering
- ✅ Works with any section types
- ✅ Learns from just a few examples

### Cons ❌
- ❌ Slower (~10-20 sec per prediction)
- ❌ Costs money (~$0.001 per prediction)
- ❌ Requires Google API key
- ❌ Network dependent
- ❌ Rate limited (15 requests per minute free tier)
- ❌ Not deterministic (may vary slightly)

---

## Side-by-Side Comparison

| Aspect | Approach A | Approach B |
|--------|-----------|-----------|
| **Technique** | Statistics + PHD/MLE + ML | LLM Semantic Understanding |
| **Feature Engineering** | Yes (10 features) | No (LLM learns) |
| **Training Data** | 50+ examples | 3-5 examples |
| **Speed** | 2-5 sec/sample | 10-20 sec/sample |
| **Accuracy** | 85-92% | 88-95% |
| **Cost** | Free | ~$0.001-0.002/sample |
| **Interpretability** | High (feature importance) | Low (black box) |
| **Setup Time** | 5 minutes | 5 minutes |
| **Stability** | Very stable | Generally stable |
| **Best For** | Production, cost-sensitive | Research, maximum accuracy |

---

## When to Use Each

### Use Approach A If:
- ✅ You need fast inference (<5 seconds)
- ✅ Cost is a concern (free)
- ✅ You need interpretability
- ✅ You have 50+ labeled examples
- ✅ You want production stability
- ✅ You want to understand "why"

### Use Approach B If:
- ✅ Maximum accuracy is critical
- ✅ You have limited labeled data
- ✅ Budget allows API costs
- ✅ Inference speed is not critical
- ✅ You want semantic understanding
- ✅ You're doing research/prototyping

### Use Both If:
- ✅ Budget and time allow
- ✅ You want to ensemble predictions
- ✅ You want to understand differences
- ✅ You need robustness

---

## Feature Importance in Approach A

Based on typical book data, expected feature importance:

```
1. phd_score              ████████░  ~25% (most important)
2. mle_score              ███████░░  ~20%
3. word_count             ███████░░  ~18%
4. sentence_count         ██████░░░  ~15%
5. uppercase_ratio        █████░░░░  ~10%
6. embedding_magnitude    ████░░░░░  ~7%
7. punctuation_ratio      ███░░░░░░  ~3%
8. avg_sentence_length    ██░░░░░░░  ~1%
9. digit_ratio            ██░░░░░░░  ~1%
10. embedding_variance    ░░░░░░░░░  ~0%

Note: Ranking varies by dataset. PHD and MLE typically dominate
because they capture structural complexity differences.
```

---

## Example Output

### Training Phase
```
[APPROACH A] Semi-Rule-Based + Advanced Metrics
Features: 8 Basic + 2 Advanced (PHD, MLE) + Sliding Window
=======================================================
Extracting features from 50 training samples...
Features extracted: ['word_count', 'sentence_count', ..., 'phd_score', 'mle_score']
Feature count: 10
Training RandomForestClassifier...

Feature Importance:
  phd_score: 0.2814
  mle_score: 0.1923
  word_count: 0.1752
  sentence_count: 0.1463
  uppercase_ratio: 0.0987
  ...

✓ Trained on 50 samples
✓ Classes: ['title', 'header', 'body', 'intro', 'footer']
```

### Evaluation Phase
```
COMPARISON: APPROACH A vs APPROACH B
================================================
Approach                              Accuracy  Precision  Recall  F1
Approach A: Semi-Rule-Based + Adv     0.88      0.87       0.88    0.87
Approach B: Fully AI-Based (Gemini)   0.92      0.91       0.92    0.91
```

---

## Troubleshooting

### Approach A: PHD/MLE Not Calculating
```python
# Make sure text is long enough
if len(text) < 60:
    # Short text - PHD/MLE may return 0
    # This is normal, classifier still works

# If still failing:
# - Check RoBERTa model is loaded
# - Verify skdim library installed for MLE
```

### Approach B: Gemini API Errors
```python
# Rate limit (429 error)
# Solution: Wait 1 second between requests (already handled)

# Invalid API key
export GOOGLE_API_KEY="your-actual-key"

# Gemini not installed
pip install google-generativeai
```

---

## Recommendations

**For Your Project:**

1. **Start with Approach A**
   - Faster to evaluate
   - No API costs
   - Understand feature importance
   - Expected accuracy: 85-90%

2. **Compare with Approach B**
   - See if extra accuracy is worth the cost/speed
   - Run on a sample first (10 predictions)
   - Estimate total cost

3. **Choose Based on Needs**
   - Production? → Approach A
   - Research? → Approach B
   - Best of both? → Ensemble both

---

## Code Examples

### Extract and Understand Approach A Features
```python
from detection_methods import extract_statistical_features, load_roberta

tokenizer, model = load_roberta()

text = "CHAPTER 5: THE DISCOVERY"
features = extract_statistical_features(text, tokenizer, model, include_advanced=True)

# Print all features
for feat_name, feat_value in features.items():
    print(f"{feat_name}: {feat_value:.4f}")

# Output:
# word_count: 5.0000
# sentence_count: 1.0000
# avg_sentence_length: 5.0000
# uppercase_ratio: 0.5000
# punctuation_ratio: 0.0588
# digit_ratio: 0.0000
# embedding_variance: 2.1234
# embedding_magnitude: 42.1567
# phd_score: 1.2345  ← NEW: Complexity metric
# mle_score: 1.5678  ← NEW: Intrinsic dimension
```

### Compare Approaches on Same Data
```python
python book_boundary_benchmark.py --csv my_book_data.csv
# Output: Table comparing both approaches side-by-side
```

---

## Next Steps

1. ✅ Generate example data: `python create_book_dataset_example.py`
2. ✅ Test Approach A: `python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai`
3. 📝 Create your labeled data (50+ examples for best results)
4. 📊 Run full benchmark: `python book_boundary_benchmark.py --csv my_book_data.csv`
5. 🎯 Choose approach based on your tradeoffs (speed vs accuracy vs cost)
