# 🎬 Sentiment Analysis Bot – IMDb Movie Reviews

### From Traditional Machine Learning to Deep Learning and Generative AI: Evaluating Sentiment Classification Approaches

An interactive AI-powered sentiment analysis application that compares four different approaches for classifying IMDb movie reviews as **Positive or Negative**.

Built using Python, Scikit-learn, TensorFlow/Keras, OpenAI GPT-4o-mini, and Streamlit.

---

## 📌 1. Project Overview

This project explores and compares four different approaches to sentiment classification:

1. **Classical Machine Learning:** TF-IDF + Logistic Regression
2. **Probabilistic Classification:** TF-IDF + Naive Bayes
3. **Deep Learning:** LSTM (Long Short-Term Memory)
4. **Generative AI:** GPT-4o-mini using prompt engineering

The objective is to evaluate the models based on accuracy, precision, recall, F1-score, computational efficiency, and practical usability.

The project also provides an interactive Streamlit application for sentiment prediction, model analysis, and comparison.

---

## 🎯 2. Problem Statement

Sentiment classification of movie reviews is challenging because of:

- Sarcasm and mixed opinions.
- Context-dependent expressions.
- Negation and nuanced language.
- Long textual narratives.
- Complex relationships between words.

This project investigates how traditional machine learning, deep learning, and generative AI approaches handle these challenges.

---

## 🎯 3. Project Objectives

- Develop a traditional machine-learning sentiment classification pipeline.
- Implement a probabilistic classification approach.
- Design and train an LSTM-based deep-learning model.
- Evaluate GPT-based sentiment classification using multiple prompting strategies.
- Compare all four models using quantitative evaluation metrics.
- Develop an interactive application for sentiment prediction and model analysis.

---

## 📂 4. Dataset Description

**Dataset:** IMDb Large Movie Review Dataset

**Dataset Size:** 50,000 labeled movie reviews.

**Sentiment Classes:**
- Positive
- Negative

**Dataset Attributes:**
- `review_text`: Movie review content.
- `sentiment`: Positive or Negative classification.

Dataset source: https://ai.stanford.edu/~amaas/data/sentiment/

---

## 🧠 5. Models and Methodology

### 1. Logistic Regression – Baseline Model

**Technique:** TF-IDF + Logistic Regression

- Converts text into numerical TF-IDF features.
- Uses statistical classification to predict sentiment.
- Provides fast training and prediction.
- Serves as the traditional machine-learning baseline.

### 2. Naive Bayes – Probabilistic Model

**Technique:** TF-IDF + Multinomial Naive Bayes

- Uses probability-based classification.
- Estimates sentiment based on word distributions.
- Computationally lightweight.
- Suitable for traditional text classification.

### 3. LSTM – Deep Learning Model

**Technique:** Long Short-Term Memory Neural Network

The LSTM model was implemented and trained using TensorFlow/Keras.

**Model Architecture:**

- TextVectorization layer for text processing.
- Embedding layer (128 dimensions).
- LSTM layer (64 units).
- Dropout (30%).
- Dense layer (32 units).
- Dropout (40%).
- Sigmoid output for binary sentiment classification.

**Key Capabilities:**
- Learns sequential patterns in text.
- Captures relationships between words.
- Supports positive and negative sentiment prediction.
- Provides a deep-learning comparison against traditional ML models.

### 4. GPT – Large Language Model

**Model:** GPT-4o-mini

**Prompting Strategies:**
- Zero-shot prompting.
- Few-shot prompting.
- Chain-of-thought-style prompting strategy.

Uses contextual language understanding for sentiment classification without training a separate GPT model on the IMDb dataset.

---

## 📊 6. Model Evaluation Results

The four models were evaluated using accuracy, precision, recall, and F1-score.

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 88.00% | 87.88% | 88.16% | 88.02% |
| Naive Bayes | 83.20% | 86.53% | 78.66% | 82.40% |
| LSTM | 86.01% | 86.92% | 84.78% | 85.84% |
| GPT-4o-mini | 97.75% | 98.89% | 96.74% | 97.80% |

### Key Findings

- **GPT-4o-mini:** Achieved the highest accuracy at 97.75%.
- **Logistic Regression:** Provided a strong balance of accuracy and computational efficiency.
- **LSTM:** Outperformed Naive Bayes and demonstrated the effectiveness of sequential deep-learning techniques.
- **Naive Bayes:** Provided a lightweight probabilistic classification approach.

**Overall Finding:** GPT achieved the highest predictive performance, while traditional machine learning offered computational efficiency and LSTM demonstrated the value of deep learning for sequential text classification.

---

## 💻 7. Streamlit Application

The project includes an interactive Streamlit application.

### Key Features

- Interactive movie review sentiment prediction.
- Classical ML sentiment classification.
- LSTM-based sentiment prediction.
- GPT-based sentiment classification.
- Model performance comparison.
- Evaluation metrics and visualizations.
- Interactive chatbot functionality.
- Review analysis and prediction history.
- Review URL-based analysis, where supported by the application.

---

## 🛠️ 8. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow / Keras |
| NLP | TF-IDF, TextVectorization |
| Neural Network | LSTM |
| Generative AI | OpenAI GPT-4o-mini |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Web Application | Streamlit |
| Version Control | Git and GitHub |

---

## 📁 9. Project Structure

```text
sentiment-analysis-bot/
│
├── app/
│   ├── streamlit_app.py
│   ├── streamlit_app_lstm.py
│   └── train_lstmB.py
│
├── configs/
│
├── data/
│   └── aclImdb/
│
├── models/
│   ├── lstm_sentiment.keras
│   ├── lstm_sentiment.weights.h5
│   └── lstm_vocabulary.csv
│
├── results/
│   ├── lstm_accuracy.png
│   ├── lstm_confusion_matrix.png
│   ├── lstm_eval.csv
│   ├── lstm_loss.png
│   ├── lstm_roc_curve.png
│   └── lstm_training_history.csv
│
├── scripts/
├── src/
├── report/
│
├── requirements.txt
└── README.md
```

*Note: The actual application and training filenames may vary depending on the selected version.*

---

## ⚙️ 10. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/DShashank20/sentiment-analysis-bot.git
```

### Step 2: Navigate to the Project

```bash
cd sentiment-analysis-bot
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure OpenAI API Key

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

Never upload your API key to GitHub.

### Step 6: Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser.

*If you use a different Streamlit entry-point file, replace the filename with the correct application script.*

---

## 🚀 11. Deployment

The application is designed for deployment using Streamlit Community Cloud.

Deployment requires:
- GitHub repository.
- Requirements file.
- Trained LSTM model files.
- Required vocabulary files.
- OpenAI API key configured through Streamlit secrets.

---

## 🔮 12. Future Scope

Potential future enhancements include:

- Multiclass sentiment and emotion classification.
- Multilingual sentiment analysis.
- Fine-tuning advanced transformer models.
- Improving LSTM architecture and performance.
- Real-time sentiment analysis for large review datasets.
- Aspect-based sentiment analysis.
- Cloud deployment and mobile application integration.

---

## 🏁 13. Conclusion

This project demonstrates a comparative evaluation of traditional machine learning, deep learning, and generative AI for movie-review sentiment classification.

The experimental results show that GPT-4o-mini achieved the highest accuracy, Logistic Regression provided efficient traditional classification, LSTM demonstrated sequential text learning capabilities, and Naive Bayes offered a lightweight probabilistic alternative.

The interactive Streamlit application brings these approaches together into a unified platform for sentiment prediction and comparative analysis.

**The project highlights the trade-offs between predictive performance, computational efficiency, and practical usability across different AI approaches.**

---
