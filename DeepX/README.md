# DeepX - Aspect-Based Sentiment Analysis API

A FastAPI-based web service for Arabic/English aspect-based sentiment analysis. Classifies multiple aspects (food, service, ambiance, etc.) as positive, negative, or neutral.

## 🚀 Quick Start

### Run the Backend
```bash
cd web/backend
python main.py
```

### Run the Frontend
```bash
cd web/frontend
streamlit run streamlit_app.py
```

### Convert Data
```bash
python src/data/convert_source_to_preprocessed.py --input "your_data.csv" --output "processed.csv"
```

## 📁 Project Structure

```
DeepX/
├── models/                 # Trained ML models
│   └── fast_local/        # DistilBERT model for inference
├── src/
│   └── data/
│       └── convert_source_to_preprocessed.py  # Data conversion utility
├── web/
│   ├── backend/           # FastAPI server
│   │   ├── main.py       # API endpoints
│   │   └── requirements.txt
│   └── frontend/          # Streamlit UI
│       └── streamlit_app.py
├── requirements.txt       # Python dependencies
└── README.md
```

## 🔧 API Endpoints

- `GET /` - Health check
- `GET /categories` - Get available business categories
- `POST /predict` - Sentiment prediction for review text
- `POST /convert` - Convert uploaded data to model format

## 📊 Model Performance

- **Accuracy**: 89.64%
- **F1 Macro**: 75.97%
- **Recall Macro**: 71.59%
- **Architecture**: DistilBERT (multilingual)

## 🛠 Data Conversion

The system can process any review data format:

- **CSV files** with review columns
- **Excel files** (.xlsx/.xls)
- **JSON files** (arrays of review objects)
- **TXT files** (plain text or scripts referencing data)

All data is converted to the standardized format for sentiment analysis.
- [ ] Tokenize Arabic text using appropriate tokenizer (e.g., Farasa, CAMeL)
- [ ] Create aspect-sentiment pairs for training
- [ ] Handle multi-label scenarios (one review → multiple aspects)
- [ ] Encode business_category for model input

---

### Phase 2: Model Development (Weeks 2-3)

#### 2.1 Baseline Model
- [ ] Build a simple baseline (e.g., rule-based or traditional ML)
- [ ] Use TF-IDF + classifier (SVM, Random Forest)
- [ ] Evaluate baseline performance

#### 2.2 Deep Learning Model (Primary)
- [ ] **Architecture**: Multi-task learning model
  - Input: Review text + business_category
  - Output: Multiple heads (one per aspect type)
- [ ] **Backbone**: 
  - Arabic BERT (e.g., AraBERT, CAMeLBERT)
  - Or multilingual model (mBERT, XLM-R)
- [ ] **Training strategy**:
  - Joint learning for all aspects
  - Handle aspect-specific classification heads

#### 2.3 Category Generalization
- [ ] Include business_category as auxiliary input
- [ ] Use category embeddings or concatenation
- [ ] Test on unseen categories (train on subset, test on held-out)
- [ ] Implement category-aware attention mechanism

#### 2.4 Model Evaluation
- [ ] Metrics: Accuracy, Precision, Recall, F1 per aspect
- [ ] Per-category performance analysis
- [ ] Confusion matrix visualization

---

### Phase 3: Web Application Development (Week 4)

#### 3.1 Backend API
- [ ] Create FastAPI or Flask API
- [ ] Load trained model
- [ ] Endpoints:
  - `POST /predict` — Submit review, get aspect sentiments
  - `GET /categories` — List supported business categories
  - `GET /aspects` — List detectable aspects

#### 3.2 Frontend
- [ ] Build React/Vue dashboard
- [ ] Features:
  - Text input for review
  - Dropdown for business category
  - Visual display of aspect sentiments (positive=green, negative=red, neutral=gray)
  - Confidence scores
  - Sample reviews for demo

#### 3.3 Deployment
- [ ] Containerize with Docker
- [ ] Set up CI/CD pipeline
- [ ] Deploy to cloud (Render, Railway, or local)

---

## 📁 Expected File Structure

```
DeepX/
├── data/
│   ├── raw/
│   │   └── DeepX_train.csv
│   └── processed/
│       └── cleaned_data.csv
├── models/
│   ├── baseline/
│   │   └── tfidf_classifier.pkl
│   └── transformer/
│       └── best_model/
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   ├── models/
│   │   ├── baseline.py
│   │   └── transformer_model.py
│   └── api/
│       └── main.py
├── web/
│   ├── frontend/
│   │   └── (React/Vue app)
│   └── backend/
│       └── (FastAPI app)
├── notebooks/
│   └── eda.ipynb
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🛠 Tech Stack Recommendation

| Component | Technology |
|-----------|------------|
| Data Processing | Pandas, NumPy, PyArabic |
| Tokenization | Farasa, transformers (AraBERT) |
| Deep Learning | PyTorch, transformers |
| API | FastAPI |
| Frontend | React + Tailwind CSS |
| Deployment | Docker, Railway/Render |

---

## ⚠️ Potential Challenges

1. **Arabic text preprocessing** — Requires specialized tokenization
2. **Class imbalance** — Likely more positive than negative/neutral
3. **Aspect variability** — Different categories have different aspects
4. **Mixed languages** — Arabic + English in same review
5. **Limited aspects per review** — Not all aspects present in every review

---

## 📈 Success Metrics

| Metric | Target |
|--------|--------|
| Overall F1 Score | > 0.80 |
| Per-aspect F1 | > 0.75 |
| Category generalization | > 0.70 on unseen categories |
| API response time | < 2 seconds |

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone <repository-url>

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Explore the data
jupyter notebook notebooks/eda.ipynb
```

---

## 📝 License

MIT License