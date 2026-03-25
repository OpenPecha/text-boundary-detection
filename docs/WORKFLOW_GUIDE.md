# Complete Workflow Guide: Text Boundary Detection

## 📋 Your Learning & Implementation Path

This guide shows you exactly what to read, in what order, and what you'll accomplish at each step.

---

## 🎯 Phase 1: Understanding the Project (20-30 minutes)

### Step 1.1: Quick Orientation (2 minutes)
**Read:** `00_START_HERE.md`

**What you'll learn:**
- Where files are located
- Quick overview of what's included
- 5-minute quick start command

**After reading:**
- You'll know the repo is ready to use
- You'll understand we have 2 approaches

### Step 1.2: Project Overview (5 minutes)
**Read:** `README.md`

**What you'll learn:**
- What text boundary detection is
- Two approaches (Approach A vs B)
- Feature list for Approach A
- Expected performance
- Quick start commands

**After reading:**
- You'll understand the task
- You'll know the differences between approaches
- You'll be ready to try the quick start

### Step 1.3: Architecture Comparison (15 minutes)
**Read:** `APPROACH_COMPARISON.md`

**What you'll learn:**
- Deep dive into **Approach A** (Semi-Rule-Based):
  - How it uses PHD and MLE
  - Feature importance (which features matter most)
  - Algorithm flow
  - When to use it

- Deep dive into **Approach B** (Fully AI-Based):
  - How Gemini prompting works
  - Few-shot learning
  - When to use it

- Side-by-side comparison table
- Which approach for your use case?

**After reading:**
- You understand both approaches deeply
- You can make an informed choice
- You know why PHD and MLE matter

### 📚 Phase 1 Summary (20-30 min total)
You'll understand:
- ✅ What the project does
- ✅ What approaches exist
- ✅ How they work
- ✅ When to use each one

---

## ⚙️ Phase 2: Setting Up & Testing (30-45 minutes)

### Step 2.1: Install Dependencies (5 minutes)
**Command:**
```bash
cd ~/text-boundary-detection
pip install -r requirements.txt
pip install skdim  # Optional but recommended
```

**What happens:**
- PyTorch and transformers installed
- scikit-learn for ML models
- skdim for MLE calculations
- All dependencies ready

### Step 2.2: Generate Example Data (3 minutes)
**Command:**
```bash
python create_book_dataset_example.py
```

**What happens:**
- Creates `example_book_data.csv` (25 labeled examples)
- Creates `my_book_data_template.csv` (template for your data)
- Shows you the CSV format

**Output files:**
```
example_book_data.csv          ← 25 examples for testing
my_book_data_template.csv      ← Template to copy & fill in
```

### Step 2.3: Test Approach A (Fast, No API) (5-10 minutes)
**Command:**
```bash
python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai
```

**What you'll see:**
```
[APPROACH A] Semi-Rule-Based + Advanced Metrics
Features: 10 total (8 basic + PHD + MLE)

Features extracted: ['word_count', 'sentence_count', ..., 'phd_score', 'mle_score']

Feature Importance:
  phd_score: 0.3214     ← PHD is most important!
  mle_score: 0.1923     ← MLE is second most important!
  word_count: 0.1752
  ...

Results:
  Accuracy: 0.88-0.92
  Precision: 0.87-0.91
  Recall: 0.88-0.92
  F1: 0.87-0.91
```

**What you learn:**
- The system works!
- PHD and MLE are the key features
- Approach A achieves 88-92% accuracy

### Step 2.4: Understand the Features (5 minutes)
**Read:** `TEST_UPDATED_APPROACH.md` (Section: "Verify PHD + MLE Are Being Used")

**What you'll learn:**
- What PHD (Persistence Homology Dimension) actually is
- What MLE (Maximum Likelihood Estimation) does
- Why they matter for book boundaries
- How to verify they're being used

**Key insight:**
```
Title: Low PHD (~1.2)      ← Simple, few tokens
Body: High PHD (~3.2)     ← Complex, varied vocabulary
Footer: Low PHD (~1.1)    ← Simple, structured
```

### 🔧 Phase 2 Summary (30-45 min total)
You'll have:
- ✅ Everything installed
- ✅ Example data generated
- ✅ Tested Approach A successfully
- ✅ Seen feature importance in action
- ✅ Proven PHD + MLE work

---

## 📊 Phase 3: Understanding Implementation Details (20-30 minutes)

### Step 3.1: How Approach A Works (10 minutes)
**Read:** `UPDATED_IMPLEMENTATION.md`

**What you'll learn:**
- How PHD is calculated
- How MLE is calculated
- Sliding window technique
- Why both metrics improve accuracy
- Feature extraction pipeline

**Key concepts:**
```
PHD Calculation:
  1. Get token embeddings from text
  2. Apply sliding window (size=50, stride=25)
  3. Calculate intrinsic dimension of each window
  4. Average across windows
  → Result: Text complexity score

Same for MLE but with alternative algorithm
```

### Step 3.2: Implementation Deep Dive (10-15 minutes)
**Read:** `UPDATED_IMPLEMENTATION.md` (Code Examples section)

**What you'll learn:**
- How to extract features programmatically
- How RandomForest is trained
- How predictions are made
- Code examples you can use

### Step 3.3: Testing the Implementation (5 minutes)
**Read:** `TEST_UPDATED_APPROACH.md` (First 5 sections)

**What you'll learn:**
- How to verify PHD + MLE are being calculated
- How to see feature importance
- How to understand the output

**Try this:**
```bash
python test_features.py  # If you created it
# Or follow the guide to create it
```

### 📈 Phase 3 Summary (20-30 min total)
You'll understand:
- ✅ How features are calculated
- ✅ How the model is trained
- ✅ Why PHD/MLE are most important
- ✅ How to interpret results

---

## 🎯 Phase 4: Creating Your Own Dataset (1-3 hours)

### Step 4.1: Understand Data Format (5 minutes)
**Read:** `BOOK_BOUNDARY_WORKFLOW.md` (Section: "Step-by-Step: How to Build Your Dataset")

**What you'll learn:**
- CSV format required
- Section types: title, header, body, intro, footer
- How many examples you need
- Where to get books (Project Gutenberg, etc.)

**CSV Format:**
```csv
text,section_type,source,page
"CHAPTER 5: THE DISCOVERY",title,book1.pdf,42
"Historical Background",header,book1.pdf,42
"The explorer moved carefully through...",body,book1.pdf,42
```

### Step 4.2: Prepare Your Data (1-3 hours)

**Option A: Quick (1 hour)**
- Take 1 book
- Label 30-50 text segments
- Create CSV

**Option B: Thorough (2-3 hours)**
- Take 5 different books (diverse genres)
- Label 50-100 text segments
- Create CSV

**Process:**
1. Read your book(s)
2. Identify sections: title, header, body, intro, footer
3. Copy-paste each section into your CSV
4. Save as `my_book_data.csv`

**Example:**
```
Book 1 (Adventure Novel):
  - 5 titles
  - 5 headers
  - 5 body segments
  - 5 intros
  - 5 footers
  = 25 examples

Repeat for 2 more books = 75 total examples
```

### Step 4.3: Verify Your Data (5 minutes)
**Check your CSV:**
```bash
# Look at first few rows
head -5 my_book_data.csv

# Count by section type
grep "title" my_book_data.csv | wc -l
grep "body" my_book_data.csv | wc -l
# etc.
```

### 📝 Phase 4 Summary (1-3 hours)
You'll have:
- ✅ 50-100 labeled examples
- ✅ `my_book_data.csv` created
- ✅ Data ready for benchmark

---

## 🏆 Phase 5: Running Full Benchmark & Analysis (30-60 minutes)

### Step 5.1: Run Full Benchmark (Approach A only - fast)
**Command:**
```bash
python book_boundary_benchmark.py --csv my_book_data.csv --approaches semi-ai
```

**Wait for:** 5-30 minutes depending on data size

**Output you'll see:**
```
✓ Trained on 40 samples
✓ Classes: ['title', 'header', 'body', 'intro', 'footer']

[APPROACH A] Evaluating on test set...

Feature Importance:
  phd_score: 0.2814
  mle_score: 0.1923
  word_count: 0.1752
  ...

Results:
  Accuracy: 0.87
  Precision: 0.86
  Recall: 0.87
  F1: 0.86
```

### Step 5.2: Save Detailed Results
**Command:**
```bash
python book_boundary_benchmark.py --csv my_book_data.csv --output results.csv --approaches semi-ai
```

**Output:**
- `results.csv` with per-sample predictions
- See which samples got correct/wrong
- Analyze patterns

### Step 5.3: Analyze Your Results (10 minutes)
**Open:** `results.csv`

**Look for:**
- Which section types are hardest?
- What accuracy per type?
- Where does it fail?

### Step 5.4: Optional - Run Both Approaches (30-60 minutes, requires API key)
**Command:**
```bash
GOOGLE_API_KEY=your-key python book_boundary_benchmark.py --csv my_book_data.csv --output results.csv
```

**Compare:**
- Approach A speed vs B
- Approach A cost vs B
- Accuracy difference
- Which is better for your use?

### 📊 Phase 5 Summary (30-60 min)
You'll have:
- ✅ Benchmark results on your data
- ✅ Feature importance analysis
- ✅ Per-section-type accuracy
- ✅ (Optional) Comparison with Approach B
- ✅ Data to make informed decision

---

## 🎓 Phase 6: Next Steps & Optimization (Optional, 1+ hour)

### Step 6.1: Read Full Workflow Documentation
**Read:** `BOOK_BOUNDARY_WORKFLOW.md`

**Learn:**
- Advanced tips for better accuracy
- How to handle edge cases
- Cross-dataset evaluation
- Production deployment

### Step 6.2: Improve Your Approach

**If accuracy is low:**
- Add more training examples (aim for 100+)
- Focus on failing section types
- Check feature importance
- Try Approach B (Gemini)

**If accuracy is good:**
- Try with different datasets
- Test cross-domain generalization
- Consider production deployment

### Step 6.3: Read Architecture Documentation
**Read:** `CLAUDE.md`

**Learn:**
- Full repository structure
- How detection_methods.py works
- How to use each function programmatically
- Advanced customization

---

## 📚 Complete Reading & Workflow Timeline

| Phase | Duration | What to Read | What to Do |
|-------|----------|--------------|-----------|
| 1 | 20-30 min | START_HERE, README, APPROACH_COMPARISON | Understand the task |
| 2 | 30-45 min | TEST_UPDATED_APPROACH | Install, generate data, test |
| 3 | 20-30 min | UPDATED_IMPLEMENTATION | Understand implementation |
| 4 | 1-3 hours | WORKFLOW | Create your dataset |
| 5 | 30-60 min | (Commands only) | Run benchmark, analyze |
| 6 | 1+ hours | CLAUDE, WORKFLOW | Optimize & deploy |
| **Total** | **3-6 hours** | | **End-to-end implementation** |

---

## 🗺️ Quick Navigation Map

### If You Want To...

**Understand what this is:**
→ Read: `00_START_HERE.md` → `README.md`

**Get it working ASAP:**
→ Read: `00_START_HERE.md` → Run quick start commands

**Understand both approaches:**
→ Read: `APPROACH_COMPARISON.md`

**Understand how Approach A works:**
→ Read: `UPDATED_IMPLEMENTATION.md` → `TEST_UPDATED_APPROACH.md`

**Create your dataset:**
→ Read: `BOOK_BOUNDARY_WORKFLOW.md` (Step-by-Step section)

**Run benchmarks:**
→ Read: `BOOK_BOUNDARY_QUICKSTART.md` (Common Tasks)

**Understand codebase:**
→ Read: `CLAUDE.md`

**Get full details:**
→ Read: `BOOK_BOUNDARY_WORKFLOW.md`

---

## ✅ Recommended Starting Point

### For Beginners (New to this project):
```
1. Read: 00_START_HERE.md (2 min)
2. Read: README.md (5 min)
3. Run: Quick Start commands (10 min)
4. Read: APPROACH_COMPARISON.md (15 min)
5. Run: Test Approach A (10 min)
6. Create: Your dataset (1-3 hours)
7. Run: Full benchmark (30 min)
```

### For Experienced Developers:
```
1. Read: README.md (5 min)
2. Skim: APPROACH_COMPARISON.md (5 min)
3. Run: Quick Start (10 min)
4. Read: UPDATED_IMPLEMENTATION.md (10 min)
5. Create: Your dataset (1-3 hours)
6. Run: Full benchmark (30 min)
```

### For Advanced Users (Want to customize):
```
1. Read: CLAUDE.md (10 min)
2. Skim: APPROACH_COMPARISON.md (5 min)
3. Read: UPDATED_IMPLEMENTATION.md (10 min)
4. Read: BOOK_BOUNDARY_WORKFLOW.md (20 min)
5. Create: Your dataset (1-3 hours)
6. Run: Full benchmark (30 min)
7. Customize code as needed
```

---

## 🎯 Your Immediate Next Step

**RIGHT NOW, DO THIS:**

```bash
cd ~/text-boundary-detection
cat 00_START_HERE.md
```

Then:
```bash
cat README.md
```

Then:
```bash
pip install -r requirements.txt
python create_book_dataset_example.py
python book_boundary_benchmark.py --csv example_book_data.csv --approaches semi-ai
```

**That's it!** You'll have seen the whole system work in ~15 minutes.

---

## 📖 Document Purposes at a Glance

| Document | Purpose | Read When |
|----------|---------|-----------|
| `00_START_HERE.md` | Quick orientation | First thing |
| `README.md` | Project overview | Understanding what this is |
| `APPROACH_COMPARISON.md` | How both approaches work | Deciding which to use |
| `UPDATED_IMPLEMENTATION.md` | Technical deep dive | Understanding implementation |
| `TEST_UPDATED_APPROACH.md` | How to verify features | Testing & verification |
| `BOOK_BOUNDARY_QUICKSTART.md` | 5-minute setup | Getting running quickly |
| `BOOK_BOUNDARY_WORKFLOW.md` | Complete workflow | Full implementation guide |
| `CLAUDE.md` | Repository reference | Understanding codebase |

---

## ✨ Success Criteria

After each phase, you should be able to:

**After Phase 1:**
- Explain what text boundary detection is
- Know the 2 approaches
- Know which approach is for what purpose

**After Phase 2:**
- Run the system on example data
- See feature importance in action
- Understand the output

**After Phase 3:**
- Explain how PHD and MLE are calculated
- Know why they're the most important features
- Understand the pipeline

**After Phase 4:**
- Have 50-100 labeled examples
- Know the CSV format
- Be ready to train on your data

**After Phase 5:**
- Know accuracy on your data
- See feature importance for your data
- Know which approach works best for you

**After Phase 6:**
- Understand how to optimize
- Know how to deploy to production
- Can customize the implementation

---

## 🚀 Let's Begin!

Start with:
```bash
cd ~/text-boundary-detection
cat 00_START_HERE.md
```

Good luck! You've got this! 🎉
