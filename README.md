# Group 16 – NLP Model Benchmarking

**MSC Business Analytics · Text Analytics Group Project**

## Project Summary
Benchmark Logistic Regression vs Linear SVM on TF-IDF features using the UCI Sentiment Labelled Sentences dataset (Amazon + IMDb + Yelp, 3 000 binary-labelled sentences).

## Required Structure (followed exactly)
1. Data cleaning (Regular Expression)
2. Text preprocessing
3. Exploratory text analytics
4. Text representation – TF-IDF
5. Building models: Model 1 (Logistic Regression) & Model 2 (Linear SVM)
6. Model evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC)
7. Model comparison
8. Best model
9. Interpretation
10. Python + Streamlit application

## Key Results (test set)
| Model                    | Accuracy | Precision | Recall | F1    | ROC-AUC |
|--------------------------|----------|-----------|--------|-------|---------|
| Logistic Regression      | 0.8083   | 0.7937    | 0.8333 | 0.8130| 0.8819  |
| Linear SVM               | 0.7967   | 0.7834    | 0.8200 | 0.8013| 0.8717  |

**Best model**: Logistic Regression (highest F1)

## Files
| File | Description |
|------|-------------|
| `nlp_benchmark_analysis.py` | Full analysis pipeline (steps 1–9) |
| `app.py` | Streamlit interactive application |
| `sentiment_data.csv` | Combined dataset |
| `tfidf_vectorizer.joblib` | Fitted TF-IDF vectoriser |
| `model_lr.joblib` | Trained Logistic Regression |
| `model_svm.joblib` | Trained Linear SVM |
| `metrics.json` | Evaluation metrics & top features |
| `requirements.txt` | Python dependencies |

## How to Run Locally
```bash
pip install -r requirements.txt
python nlp_benchmark_analysis.py   # (re)train & save artefacts
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io → New app.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy. Share the public URL in your report and presentation.

## Dataset Source
https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
