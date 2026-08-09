# 🤖 ML Intent-Based Chatbot

> An **Intent Classification Chatbot** built with **NLP text processing**, **TF-IDF Vectorization**, and **Logistic Regression**, deployable as an interactive Python application.

---

## 📌 Overview

This project implements a lightweight, machine-learning-powered chatbot that classifies user messages into predefined **intents** and returns appropriate responses. By combining classical NLP techniques—tokenization, stopword removal, stemming, and TF-IDF feature extraction—with a Logistic Regression classifier, the chatbot can understand and respond to greetings, farewells, questions about Python, Machine Learning, Artificial Intelligence, and expressions of gratitude.

**Core Technique:** Intent Classification with TF-IDF + Logistic Regression

---

## ✨ Features

- 💬 **Intent Classification** — Categorizes user input into 6 distinct intents: `greeting`, `goodbye`, `thanks`, `python`, `machine_learning`, `artificial_intelligence`
- 🧹 **NLP Preprocessing Pipeline** — Lowercasing, punctuation removal, tokenization, stopword removal, and Porter stemming
- 🔢 **TF-IDF Vectorization** — Converts cleaned text into weighted numerical vectors
- 🎯 **Logistic Regression Classifier** — Fast and interpretable multi-class intent prediction
- 💾 **Model Serialization** — Saves trained model and vectorizer as `.pkl` files for reuse
- 🌐 **Interactive Chat Interface** — Command-line chat loop for real-time conversation

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python 3.x |
| **Data Processing** | Pandas, NumPy |
| **NLP** | NLTK (PorterStemmer, Stopwords, Word Tokenize) |
| **Feature Extraction** | Scikit-Learn (TfidfVectorizer) |
| **Model** | Scikit-Learn (LogisticRegression) |
| **Evaluation** | Scikit-Learn (accuracy_score, train_test_split) |
| **Serialization** | Pickle |
| **Environment** | Jupyter Notebook |

---

## 📁 Dataset

- **File:** `chatbot.csv`
- **Records:** 63 labeled conversational samples
- **Columns:**
  - `text` — User input message
  - `intent` — Classification label
  - `response` — Predefined chatbot reply

### Intent Distribution
| Intent | Count |
|--------|-------|
| greeting | 15 |
| goodbye | 10 |
| python | 10 |
| machine_learning | 10 |
| artificial_intelligence | 10 |
| thanks | 8 |

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/chatbot-ml.git
cd chatbot-ml

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt
```
pandas
numpy
nltk
scikit-learn
pickle-mixin
```

---

## 🚀 Usage

### 1. Train the Chatbot Model
Open `Chatbot using ml.ipynb` in Jupyter Notebook and run all cells to:
- Load `chatbot.csv` into a Pandas DataFrame
- Inspect data quality (nulls, duplicates, dtypes)
- Analyze intent distribution
- Define `clean_text()` function:
  - Convert text to lowercase
  - Remove punctuation using `str.translate`
  - Tokenize words using `nltk.word_tokenize`
  - Remove English stopwords
  - Apply **Porter Stemming**
- Create `clean_text` column from user messages
- Vectorize cleaned text using **TfidfVectorizer**
- Split data into train/test sets (test_size=0.33, random_state=42)
- Train **LogisticRegression** classifier (max_iter=1000)
- Evaluate model accuracy on test set
- Save `chatbot_model.pkl` and `vectorizer.pkl` using Pickle
- Test `get_response()` function for interactive inference

### 2. Run the Chatbot
```bash
python app.py
```

### 3. How to Use
| Step | Action |
|------|--------|
| **1** | Launch the chatbot script |
| **2** | Type your message (e.g., "hello", "what is python", "bye") |
| **3** | View the chatbot's response based on predicted intent |
| **4** | Type `bye` to exit the conversation |

---

## 📊 Model Performance

### Classification Pipeline
| Step | Details |
|------|---------|
| **Dataset** | 63 conversational samples |
| **Intents** | 6 categories |
| **Preprocessing** | Lowercasing, punctuation removal, tokenization, stopword removal, Porter stemming |
| **Vectorizer** | TfidfVectorizer |
| **Model** | LogisticRegression (max_iter=1000) |
| **Train/Test Split** | 67/33 |
| **Accuracy** | ~76.2% |

### Example Conversation
**User:** hello  
**Bot:** Hello! How can I help you?

**User:** what is machine learning  
**Bot:** Machine Learning allows computers to learn patterns from data.

**User:** thanks  
**Bot:** You're welcome! Happy to help.

**User:** bye  
**Bot:** Goodbye! Have a great day.

---

## 📂 Project Structure

```
chatbot-ml/
│
├── 📓 Chatbot using ml.ipynb       # Jupyter Notebook (EDA + Model Training)
├── 🖥️ app.py                        # Python Chat Application
├── 💬 chatbot.csv                   # Labeled Conversational Dataset
├── 🤖 chatbot_model.pkl             # Serialized Trained Model
├── 📐 vectorizer.pkl                # Serialized TF-IDF Vectorizer
├── 🖼️ images.png                    # App/Notebook Screenshot
├── 📄 requirements.txt              # Python Dependencies
└── 📄 README.md                     # Project Documentation
```

> **Note:** The `.pkl` files (`chatbot_model.pkl` and `vectorizer.pkl`) are generated after running the notebook. Ensure they exist before launching `app.py`.

---

## 🖼️ Screenshot

![Interface](images.png)

---

## 🔮 Future Scope

- Expand dataset with more intents and diverse user expressions
- Integrate **TF-IDF n-grams** (bigrams/trigrams) for better context capture
- Experiment with **Naive Bayes**, **SVM**, or **Random Forest** classifiers
- Implement **confidence thresholds** to handle out-of-scope queries gracefully
- Add a **GUI or Streamlit web interface** for better user experience
- Deploy as a **REST API** using Flask or FastAPI
- Integrate **LLM fallback** for queries outside trained intents
- Add **conversation history** and context-aware multi-turn dialogue
- Support **multiple languages** using multilingual vectorizers

---

## 🙏 Acknowledgements

- [NLTK](https://www.nltk.org/) for NLP preprocessing tools
- [Scikit-Learn](https://scikit-learn.org/) for TF-IDF vectorization and Logistic Regression
- [Pandas](https://pandas.pydata.org/) for data manipulation
- [Jupyter](https://jupyter.org/) for the interactive development environment

---



> **Disclaimer:** This chatbot is for educational and demonstration purposes. It operates on predefined intents and responses and does not use external APIs or large language models for generative replies.
