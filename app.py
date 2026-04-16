import gradio as gr
import joblib

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def predict_news(text):
    if not text.strip():
        return "Please enter some news text."
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = round(max(prob) * 100, 2)
    if pred == 1:
        return f"✅ REAL NEWS — {confidence}% confidence"
    else:
        return f"🚨 FAKE NEWS — {confidence}% confidence"

demo = gr.Interface(
    fn=predict_news,
    inputs=gr.Textbox(
        lines=6,
        placeholder="Paste a news headline or article here...",
        label="News Text"
    ),
    outputs=gr.Textbox(label="Prediction"),
    title="Fake News Detector",
    description="Paste any news article or headline. The ML model will classify it as Real or Fake.",
    examples=[
        ["Scientists discover new vaccine effective against 5 strains of flu"],
        ["Government secretly putting 5G chips in vaccines, leaked docs show"]
    ]
)

if __name__ == "__main__":
    demo.launch()