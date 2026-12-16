# NLP & Sentiment Analysis of Movie Reviews

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLP](https://img.shields.io/badge/Task-Natural%20Language%20Processing-green)
![Machine Learning](https://img.shields.io/badge/ML-Text%20Classification-orange)
![Dataset](https://img.shields.io/badge/Dataset-50K%20IMDb%20Reviews-red)
![Status](https://img.shields.io/badge/Status-Completed-success)

> An end-to-end Natural Language Processing and Machine Learning project that classifies IMDb movie reviews as Positive or Negative. The project implements text cleaning, contraction expansion, tokenization, POS-guided lemmatization, negation-preserving stop-word removal, TF-IDF feature extraction, model comparison, hyperparameter tuning, and performance evaluation.

**Built for the DecodeLabs Data Science Industrial Training (Batch 2026): Project 4 — Review Sentiment Analysis.**

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Project Workflow](#project-workflow)
4. [Text Preprocessing](#text-preprocessing)
5. [Feature Extraction](#feature-extraction)
6. [Machine Learning Models](#machine-learning-models)
7. [Results](#results)
8. [Model Evaluation](#model-evaluation)
9. [Model Interpretation](#model-interpretation)
10. [Error Analysis](#error-analysis)
11. [Repository Structure](#repository-structure)
12. [Installation and Setup](#installation-and-setup)
13. [How to Run](#how-to-run)
14. [Technologies Used](#technologies-used)
15. [Limitations and Future Improvements](#limitations-and-future-improvements)
16. [Acknowledgement](#acknowledgement)
17. [Author](#author)

---

## 1. Overview

Sentiment analysis is an important application of Natural Language Processing (NLP) that helps identify opinions and emotions expressed in textual data.

The objective of this project is to develop a machine learning system that automatically determines whether an IMDb movie review expresses a positive or negative sentiment.

The project addresses the following questions:

1. How can raw movie reviews be cleaned and transformed into meaningful text features?
2. How can TF-IDF represent textual information for machine learning?
3. Which classification algorithm performs better on the dataset?
4. How does preserving negative words affect sentiment classification?
5. How accurately can the trained model classify previously unseen movie reviews?

### Project Objectives

- Perform exploratory data analysis on movie reviews.
- Clean and preprocess unstructured textual data.
- Preserve negations such as "not", "no", and "never".
- Apply tokenization and POS-guided lemmatization.
- Extract textual features using TF-IDF.
- Implement and compare machine learning classifiers.
- Optimize Multinomial Naive Bayes using cross-validation.
- Evaluate performance using standard classification metrics.
- Analyze model errors and important sentiment-related words.
- Build a function for predicting sentiment from new reviews.

---

## 2. Dataset

**Dataset Name:** IMDb Dataset of 50K Movie Reviews

**Source:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

### Dataset Description

The dataset contains 50,000 IMDb movie reviews labelled as either Positive or Negative.

| Dataset Attribute | Description |
|---|---|
| Total Reviews | 50,000 |
| Positive Reviews | 25,000 |
| Negative Reviews | 25,000 |
| Text Column | `review` |
| Target Column | `sentiment` |
| File Format | CSV |
| Dataset File | `IMDB Dataset.csv` |

### Dataset Cleaning

The notebook removes duplicate reviews before model training to reduce the risk of duplicate text appearing in both training and testing data.

| Stage | Number of Reviews |
|---|---:|
| Original Dataset | 50,000 |
| Duplicate Reviews Removed | 418 |
| Remaining Reviews | 49,582 |

The cleaned dataset is approximately balanced between positive and negative sentiment classes.

**Dataset Access:** The original CSV file is not required to be committed to this repository. Download it directly from Kaggle or use the automatic dataset-loading functionality in the notebook.

---

## 3. Project Workflow

The project follows a structured NLP and machine learning pipeline.

```mermaid
flowchart TD
    A["IMDb Movie Reviews Dataset"] --> B["Exploratory Data Analysis"]
    B --> C["Remove Duplicate Reviews"]
    C --> D["Text Cleaning"]
    D --> E["Contraction Expansion"]
    E --> F["Tokenization and POS Tagging"]
    F --> G["Negation-Preserving Stop-word Removal"]
    G --> H["WordNet Lemmatization"]
    H --> I["Train-Test Split"]
    I --> J["TF-IDF Feature Extraction"]
    J --> K["Machine Learning Models"]
    K --> L["Hyperparameter Tuning"]
    L --> M["Model Evaluation"]
    M --> N["Error Analysis and Interpretation"]
    N --> O["New Review Sentiment Prediction"]
```

## 3.1 Figures and Visualizations

This section presents the key visualizations generated during the NLP Sentiment Analysis project.

### 3.1.1 Exploratory Data Analysis (EDA)

**Class Distribution**

![Sentiment Distribution](figures/fig1.png)

**Review Length Distribution**

![Review Length Distribution](figures/fig2.png)

### 3.1.2 Text Analysis

**Word Cloud – Positive Reviews & Negative Reviews**

![Positive & negative Word Cloud](figures/fig3.png)
### 3.1.3 Model Evaluation

**Confusion Matrix**

![Confusion Matrix & ROC Curve](figures/fig5.png)

**Effect of laplace smotting on accuracy**
![Negation Ablation](figures/fig4.png)

**Strongest Positive & Negative Terms**

![Negation Ablation](figures/fig6.png)

### Main Project Stages

| Stage | Implementation |
|---|---|
| Data Collection | Kaggle IMDb dataset |
| Data Exploration| Pandas, Matplotlib and Seaborn |
| Data Cleaning | Duplicate removal and text cleaning |
| NLP Processing | Tokenization, POS tagging and lemmatization |
| Feature Extraction | TF-IDF |
| Classification | MultinomialNB, ComplementNB and LinearSVC |
| Optimization | 5-fold cross-validation |
| Evaluation | Accuracy, Precision, Recall, F1 and ROC-AUC |
| Prediction | Custom sentiment prediction function |

---

## 4. Text Preprocessing

Text preprocessing converts raw movie reviews into a structured format suitable for machine learning.

The notebook implements the following steps:

### 4.1 Text Cleaning

- Convert text into lowercase.
- Remove HTML tags.
- Remove URLs.
- Remove unnecessary characters and punctuation.
- Normalize textual content.

### 4.2 Contraction Expansion

Common contractions are expanded to preserve the meaning of sentences.

Examples:

| Original | Expanded |
|---|---|
| didn't | did not |
| wasn't | was not |
| isn't | is not |
| couldn't | could not |

### 4.3 Tokenization

Reviews are divided into individual word tokens using NLTK.

### 4.4 POS Tagging

Part-of-speech tagging identifies grammatical roles such as nouns, verbs, adjectives and adverbs.

### 4.5 Negation-Preserving Stop-word Removal

A customized stop-word list is used to preserve important negative words.

For example:

- not
- no
- nor
- never

This is important because removing negations can change the meaning of a review.

For example:

- "I am happy."
- "I am not happy."

Removing the word "not" could cause the model to interpret both sentences similarly.

### 4.6 WordNet Lemmatization

POS-guided WordNet lemmatization converts words into their base forms.

Examples:

| Original Word | Lemmatized Word |
|---|---|
| studying | study |
| went | go |
| movies | movie |
| better | good |

---

## 5. Feature Extraction

### TF-IDF Vectorization

Term Frequency–Inverse Document Frequency (TF-IDF) converts textual reviews into numerical feature vectors.

The project uses the following configuration:

| Parameter | Value |
|---|---|
| `ngram_range` | (1, 2) |
| `max_features` | 10,000 |
| `min_df` | 2 |
| `sublinear_tf` | True |
| Data Type | float32 |
| Matrix Format | SciPy CSR Sparse Matrix |

### Why TF-IDF?

- Reduces the importance of frequently occurring words.
- Highlights informative words in individual reviews.
- Supports unigram and bigram features.
- Produces sparse matrices for memory efficiency.

The vectorizer is fitted only on the training data to prevent data leakage.

---

## 6. Machine Learning Models

Three classification algorithms are implemented and compared.

### 6.1 Multinomial Naive Bayes

Multinomial Naive Bayes is the main classification algorithm.

It applies Bayes' theorem to estimate the probability of a sentiment class based on the observed textual features.

Laplace smoothing is used to handle words that do not appear in a particular class during training.

### 6.2 Complement Naive Bayes

Complement Naive Bayes is implemented as a comparison model.

It is particularly useful for text classification and can be helpful with imbalanced datasets.

### 6.3 Linear Support Vector Classifier

LinearSVC is used as an additional baseline to compare the performance of a linear margin-based classifier against Naive Bayes models.

### Model Comparison

All three models use the same TF-IDF features and held-out test set.

---

## 7. Results

The notebook uses a stratified 80/20 train-test split with a fixed random seed of 42.


### Dataset Split

| Set | Number of Reviews |
|---|---:|
| Training | 39,665 |
| Testing | 9,917 |
| Total | 49,582 |

### Model Comparison Results

The following results were obtained from the notebook execution.

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|
| MultinomialNB (α=1.0) | 86.78% | 87.13% | 86.29% | 88.41% | 87.34% |
| ComplementNB (α=1.0) | 86.77% | 87.13% | 86.41% | 88.25% | 87.32% |
| LinearSVC (C=1.0) | 89.14% | 89.50% | 89.33% | 89.81% | 89.57% |

**Observation:** LinearSVC achieved the highest test accuracy among the three comparison models. Multinomial Naive Bayes remains the primary model used for the project's probability-based prediction and final inference function.

### Hyperparameter Tuning

The Laplace smoothing parameter (`alpha`) was optimized using 5-fold cross-validation on the training data.

Tested values:

`0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0`

**Selected alpha:** 2.0

**Cross-validation accuracy:** 86.83%

**Final Multinomial Naive Bayes test accuracy:** 87.13%

---

## 8. Model Evaluation

The final Multinomial Naive Bayes model was evaluated using the held-out test set.

### Final Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 87.93% | 85.97% | 86.94% |
| Positive | 86.38% | 88.29% | 87.32% |
| Macro Average | 87.15% | 87.13% | 87.13% |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 4,247 | 693 |
| Positive | 583 | 4,394 |

### Evaluation Metrics

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** Percentage of predicted positive reviews that are actually positive.
- **Recall:** Percentage of actual positive reviews correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures how effectively the model separates positive and negative classes.

---

## 9. Model Interpretation

The project investigates which words contribute most strongly to positive and negative sentiment predictions.

For Multinomial Naive Bayes, class-specific word log probabilities are compared to identify informative terms.

This helps explain why certain words influence the model's classification decisions.

---

## 10. Error Analysis

The project examines incorrectly classified reviews, particularly those with highly confident incorrect predictions.

Potential reasons for classification errors include:

- Sarcasm and irony.
- Mixed positive and negative opinions.
- Context-dependent expressions.
- Reviews containing comparisons between movies.
- Long sentences with complex meanings.

These cases demonstrate the limitations of traditional bag-of-words approaches.

---

## 11. Negation Ablation Study

An additional experiment investigates the importance of preserving negative words during preprocessing.

Two stop-word strategies are compared on a 10,000-review sample.

| Stop-word Strategy | Accuracy | F1-Score |
|---|---:|---:|
| Custom list (negations preserved) | 83.90% | 84.17% |
| Default NLTK list (negations removed) | 83.30% | 83.58% |

**Observation:** The customized stop-word list achieved slightly better accuracy and F1-score in this experiment. The measured differences are modest and should be interpreted with the sample size and experimental setup in mind.

---

## 12. Repository Structure

```text
decodelab-ds-project4-review-sentiment-analysis/
│
├── README.md
│
├── requirements.txt
│
├── NLP_Sentiment_Analysis_Project4.ipynb
│
├── data/
│   └── README.md
│
└── models/
    ├── tfidf_vectorizer.joblib
    └── multinomial_nb.joblib
```

The `artifacts/` directory is generated when the notebook saves the trained vectorizer and final Multinomial Naive Bayes model.

The original Kaggle CSV dataset is not included in the repository.

---

## 13. Installation and Setup

### Prerequisites

- Python 3.10 or higher
- Jupyter Notebook or Google Colab
- Internet connection for downloading the dataset and NLTK resources

### Step 1: Clone the Repository

```bash
git clone https://github.com/HiraNawaz2415/decodelab-ds-project4-review-sentiment-analysis.git
```

### Step 2: Open the Project Directory

```bash
cd decodelab-ds-project4-review-sentiment-analysis
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

Open `NLP_Sentiment_Analysis_Project4.ipynb`.

---

## 14. How to Run

The notebook supports three dataset-loading options:

1. Kaggle Notebook: Attach the IMDb dataset through the Kaggle Add Data option.
2. KaggleHub: Download the dataset programmatically.
3. Local Environment: Place `IMDB Dataset.csv` in the notebook's working directory.

Run all notebook cells sequentially.

The notebook automatically downloads the required NLTK resources when needed.

After execution, the trained TF-IDF vectorizer and Multinomial Naive Bayes model are saved in the `artifacts/` directory.

---

## 15. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| NLTK | Natural Language Processing |
| Scikit-learn | Machine learning and evaluation |
| SciPy | Sparse matrix operations |
| Joblib | Model serialization |
| KaggleHub | Dataset downloading |
| Jupyter Notebook | Interactive development |

---

## 16. Limitations and Future Improvements

### Limitations

1. TF-IDF does not fully understand sentence context.
2. Sarcasm and irony can lead to incorrect predictions.
3. The dataset focuses specifically on IMDb movie reviews.
4. Naive Bayes probability estimates may not be well calibrated.
5. Sentiment labels may not perfectly represent every review's actual meaning.

### Future Improvements

- Experiment with Logistic Regression and additional SVM configurations.
- Apply character-level n-gram features.
- Compare TF-IDF with Word2Vec and other embedding methods.
- Implement VADER as a sentiment analysis baseline.
- Fine-tune transformer models such as BERT or DistilBERT.
- Investigate probability calibration and model explainability.

---

## 17. Acknowledgement

This project was developed as part of the **DecodeLabs Data Science Industrial Training, Batch 2026 — Project 4: Review Sentiment Analysis**.

Special thanks to the Kaggle dataset contributor for providing the IMDb Movie Reviews dataset.

---

## 18. Author

**Hira Nawaz**

- GitHub: [@HiraNawaz2415](https://github.com/HiraNawaz2415)

**Project:** NLP & Sentiment Analysis of Movie Reviews

**Training Program:** DecodeLabs Data Science Industrial Training — Batch 2026

---

*This project demonstrates practical applications of Natural Language Processing, text classification, and machine learning for sentiment analysis.*
