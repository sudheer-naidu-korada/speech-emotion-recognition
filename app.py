import gradio as gr
from predict import predict_emotion

def analyze_emotion(audio):
    emotion, confidence, scores = predict_emotion(audio)
    result = f"Emotion: {emotion.upper()}\nConfidence: {confidence:.1f}%"
    return result, scores

app = gr.Interface(
    fn=analyze_emotion,
    inputs=gr.Audio(sources=["microphone"], type="filepath"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Label(label="Confidence Scores")
    ],
    title="Speech Emotion Recognition",
    description="Record your voice and I will detect your emotion!",
    live=False
)

if __name__ == "__main__":
    app.launch()
