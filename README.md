# language-script-detector
👇

🌍 Multilingual Language & Script Identifier using BiLSTM

This project is a deep learning–based system for automatic language identification and script analysis of Indian languages from raw text input. It uses a Bidirectional Long Short-Term Memory (BiLSTM) neural network trained on multilingual data to classify text into supported languages with high accuracy.

In addition to language detection, the system performs script recognition by analyzing Unicode character ranges, enabling it to identify writing systems such as Devanagari, Telugu, Tamil, Kannada, Malayalam, and Bengali.

The model operates at the character level, making it robust to short texts, noisy inputs, and variations in writing styles.

🚀 Features
🔍 Language Detection: Classifies text into multiple Indian languages
📝 Script Analysis: Identifies the writing system using Unicode mapping
🧠 BiLSTM Architecture: Captures bidirectional context in sequences
📊 Confidence Score: Displays prediction certainty
🎨 Interactive UI: Built with Gradio for real-time predictions

Tech Stack
Python
TensorFlow / Keras
NumPy
Gradio

📌 Use Cases
Multilingual NLP preprocessing
Language-aware applications
Script-based text filtering
Educational demonstration of sequence models
Indic language processing research

📖 How it Works

The input text is converted into a sequence of character indices using a predefined vocabulary. This sequence is padded and fed into a trained BiLSTM model, which outputs probability scores for each language class. The predicted language is selected based on the highest probability.

Script detection is performed independently by analyzing Unicode ranges of characters, allowing the system to accurately determine the writing system used in the input text.
