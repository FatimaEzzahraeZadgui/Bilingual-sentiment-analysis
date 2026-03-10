# Bilingual-sentiment-analysis
Bilingual Sentiment Analysis (French & English)

A Deep Learning project for classifying French and English text as Positive or Negative, using a Bidirectional LSTM (BiLSTM). Integrated into a Streamlit web app for real-time predictions.

• Features

- Predict sentiment for French & English text
- Streamlit interface for easy testing
- Preprocessing handles HTML tags, special characters, and tokenization
- Visualization of model performance (confusion matrix, training curves)



• Model Architecture

BiLSTM-based classifier:

Input Text → Tokenization → Padding → Embedding → BiLSTM → LSTM → Dense → Softmax (Positive/Negative)


• Installation & Usage

1. Clone the repo

2. Install dependencies:

pip install tensorflow numpy pandas scikit-learn streamlit

3. Run Streamlit app:

streamlit run streamlit.py


• Repository Structure

streamlit.py           # Web application

pre-traitement.py      # Preprocessing & training

confusion_matrix.png   # Model evaluation

training_curves.png    # Training/validation curves

README.md


△ Note: Trained model & tokenizer not included (large files)



• Future Improvements

*Add Neutral sentiment class
*Use Transformer models (BERT, RoBERTa)
*Support additional languages
*Enhance preprocessing for informal text
