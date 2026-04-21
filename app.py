import gradio as gr
import numpy as np
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===============================
# LOAD MODEL + FILES
# ===============================

model = load_model("bilstm_6lang_10000.h5")

with open("char2idx.pkl", "rb") as f:
    char2idx = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

MAX_LEN = 180
label_to_lang = {i: lang for i, lang in enumerate(le.classes_)}

# ===============================
# SCRIPT DETECTION FUNCTION
# ===============================

def detect_script(text):
    for c in text:
        code = ord(c)

        if 0x0900 <= code <= 0x097F:
            return "Devanagari"
        elif 0x0C00 <= code <= 0x0C7F:
            return "Telugu"
        elif 0x0B80 <= code <= 0x0BFF:
            return "Tamil"
        elif 0x0C80 <= code <= 0x0CFF:
            return "Kannada"
        elif 0x0D00 <= code <= 0x0D7F:
            return "Malayalam"
        elif 0x0980 <= code <= 0x09FF:
            return "Bengali"

    return "Unknown"

# ===============================
# PREDICTION FUNCTION
# ===============================

def predict_language(text):
    if not text.strip():
        return "⚠️", "⚠️", "0%"

    seq = [[char2idx.get(c, 0) for c in text]]
    pad = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    pred = model.predict(pad, verbose=0)[0]

    idx = np.argmax(pred)
    conf = np.max(pred)

    language = label_to_lang[idx]
    script = detect_script(text)
    confidence = f"{round(conf*100,2)}%"

    return language, script, confidence

# ===============================
# CUSTOM CSS
# ===============================

custom_css = """
body {
    background: linear-gradient(135deg, #141E30, #243B55);
    color: white;
}

textarea {
    border-radius: 10px !important;
}

button {
    border-radius: 10px !important;
    background: #00c6ff !important;
    color: white !important;
    transition: 0.3s;
}

button:hover {
    transform: scale(1.05);
    background: #0072ff !important;
}

.result-box {
    text-align: center;
    font-size: 20px;
    font-weight: bold;
    padding: 15px;
    border-radius: 10px;
    background: rgba(255,255,255,0.1);
    animation: fadeIn 0.5s ease-in-out;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(10px);}
    to {opacity: 1; transform: translateY(0);}
}
"""

# ===============================
# UI DESIGN
# ===============================

with gr.Blocks(css=custom_css) as demo:

    gr.Markdown(
        """
        # 🌍 Multilingual Language Identifier  
        ### 🔍 Language + Script Detection
        
        Supports: Hindi | Telugu | Tamil | Kannada | Malayalam | Bengali
        """
    )

    input_text = gr.Textbox(
        lines=4,
        placeholder="Enter text...",
        label="✍️ Input"
    )

    detect_btn = gr.Button("🚀 Detect")

    with gr.Row():
        lang_output = gr.Textbox(label="🌐 Language", elem_classes="result-box")
        script_output = gr.Textbox(label="📝 Script", elem_classes="result-box")
        conf_output = gr.Textbox(label="📊 Confidence", elem_classes="result-box")

    gr.Examples(
        examples=[
            "नमस्ते आप कैसे हैं",
            "మీరు ఎలా ఉన్నారు",
            "வணக்கம் நண்பா",
            "ನೀವು ಚೆನ್ನಾಗಿದ್ದೀರಾ",
            "നിങ്ങൾക്ക് സുഖമാണോ",
            "আপনি কেমন আছেন"
        ],
        inputs=input_text
    )

    detect_btn.click(
        fn=predict_language,
        inputs=input_text,
        outputs=[lang_output, script_output, conf_output]
    )

# ===============================
# RUN
# ===============================

demo.launch()
