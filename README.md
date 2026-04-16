# Fake News Detector

A machine learning web app that classifies news articles as **Real** or **Fake** with confidence scoring.

## Live Demo
[Click here to try it](https://huggingface.co/spaces/reethika99/fake-news-detector)

## What it does
Paste any news headline or article — the model predicts whether it's real or fake and shows a confidence percentage.

## Tech Stack
- **Python** — core language
- **Scikit-learn** — TF-IDF vectorization + Logistic Regression
- **Gradio** — web interface
- **Hugging Face Spaces** — deployment

## Dataset
ISOT Fake News Dataset — 44,000+ articles scraped from Reuters (real) and known fake news websites.
- `True.csv` — 21,417 real news articles
- `Fake.csv` — 23,481 fake news articles

## Model Performance
- Algorithm: Logistic Regression
- Accuracy: ~98–99% on test set
- Features: TF-IDF with 10,000 top terms

## How to run locally
```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector
cd fake_news_detector
pip install -r requirements.txt
python train_model.py   # generates model.pkl and vectorizer.pkl
python app.py           # opens at http://localhost:7860
```

## Project Structure