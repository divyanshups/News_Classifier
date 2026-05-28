# News Article Classifier

Classifies news articles into **World**, **Sports**, **Business**, or **Sci/Tech** using TF-IDF + LinearSVC.

---
## Live Demo Swagger UI: 
[https://news-classifier-ed60.onrender.com/docs](https://news-classifier-ed60.onrender.com/docs)



## Dataset

[AG News](https://huggingface.co/datasets/ag_news) — 120,000 train / 7,600 test samples, 4 balanced classes.

---

## Tech Stack

Python, Scikit-learn, TF-IDF, FastAPI, Uvicorn, Pickle

---

## Models Compared

| Model | Accuracy |
|---|---|
| LinearSVC | ~92% |
| Logistic Regression | ~91% |
| Naive Bayes | ~89% |

Best model: **LinearSVC** (selected via 5-Fold Cross Validation)

---

## Project Structure

```
news-classifier/
├── app.py
├── news_classifier.pkl
├── requirements.txt
├── notebook.ipynb
└── README.md
```

---

## Run Locally

```bash
git clone https://github.com/divyanshups/News_Classifier
cd news-classifier
pip install -r requirements.txt
uvicorn app:app --reload
```

---

## API Endpoints

**POST** `/predict` — single article

```json
{ "text": "Apple launches new AI-powered processor" }
```

**POST** `/predict/batch` — up to 50 articles

```json
{ "texts": ["India wins cricket world cup", "Stock market crashes"] }
```




