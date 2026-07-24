# Twitter Sentiment Analysis Using NLP

A machine learning project that classifies tweets as **positive** or **negative** using Natural Language Processing (NLP) techniques and a Logistic Regression classifier, trained on the Sentiment140 dataset of 1.6 million tweets.

## 🧠 Overview

- **Technologies:** Python, NLP, Scikit-learn, Pandas, NumPy, NLTK
- **Dataset:** [Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) (1.6M labeled tweets)
- **Approach:** Text preprocessing + stemming → TF-IDF vectorization → Logistic Regression
- **Task:** Binary sentiment classification (0 = Negative, 1 = Positive)

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy Score On The Training Data | 0.79871953125 |
| Accuracy Score On The Testing Data | 0.77668125 |

Model accuracy = 77.6 %

## 🗂️ Project Structure

```
twitter-sentiment-analysis/
├── notebook/
│   └── Twitter_Sentiment_Analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## ⚙️ Setup & Installation

```bash
git clone https://github.com/Y23MSWD32822/twitter-sentiment-analysis-nlp.git
cd twitter-sentiment-analysis-nlp
pip install -r requirements.txt
```

You'll also need a Kaggle API key (`kaggle.json`) to download the dataset — see [Kaggle API docs](https://www.kaggle.com/docs/api).

---

## 📓 Notebook Walkthrough (Cell by Cell)

### 1. Install the Kaggle library
```python
!pip install kaggle
```
Installs the Kaggle CLI/API package, used to programmatically download datasets directly from Kaggle instead of manually downloading a zip file.

### 2. Configure Kaggle API credentials
```python
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
```
Creates the hidden `.kaggle` config folder, copies in the API key file (`kaggle.json`, generated from your Kaggle account settings), and restricts its file permissions to read/write for the owner only — required by the Kaggle API for security.

### 3. Download the dataset
```python
!kaggle datasets download -d kazanova/sentiment140
```
Uses the Kaggle API to download the Sentiment140 dataset as a `.zip` file into the Colab environment.

### 4. Extract the dataset
```python
from zipfile import ZipFile
dataset = '/content/sentiment140.zip'
with ZipFile(dataset,'r') as zip:
  zip.extractall()
  print('the data set is extracted')
```
Unzips the downloaded dataset so the raw CSV file becomes accessible for loading.

### 5. Import required libraries
```python
import numpy as np
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
```
Loads all core libraries:
- **NumPy / Pandas** — numerical and tabular data handling
- **re** — regular expressions, used to clean tweet text
- **NLTK (stopwords, PorterStemmer)** — NLP preprocessing tools
- **TfidfVectorizer** — converts text into numeric feature vectors
- **train_test_split** — splits data into training/testing sets
- **LogisticRegression** — the classification model
- **accuracy_score** — evaluation metric

### 6. Download NLTK stopwords
```python
import nltk
nltk.download('stopwords')
```
Downloads NLTK's built-in list of English stopwords (common words like "the", "is", "and") needed for text cleaning.

### 7. Preview stopwords
```python
print(stopwords.words('english'))
```
Displays the stopword list for reference — these are words that carry little to no sentiment meaning and get removed during preprocessing.

### 8. Load the raw dataset
```python
twitter_data = pd.read_csv('/content/training.1600000.processed.noemoticon.csv', encoding='Iso-8859-1')
```
Loads the CSV into a Pandas DataFrame. The `Iso-8859-1` encoding is required because the file contains non-UTF-8 characters (common with older Twitter data dumps).

### 9. Check dataset dimensions
```python
twitter_data.shape
```
Confirms the dataset size — should return `(1600000, 6)` (1.6M rows, 6 columns).

### 10. Preview the data
```python
twitter_data.head()
```
Shows the first 5 rows. At this point the columns are unnamed/default-indexed, which is fixed in the next step.

### 11. Reload with proper column names
```python
column_names = ['target','id','date','flag','user','text']
twitter_data = pd.read_csv('/content/training.1600000.processed.noemoticon.csv', names=column_names, encoding='Iso-8859-1')
```
Reloads the CSV, this time explicitly assigning meaningful column names: `target` (sentiment label), `id`, `date`, `flag`, `user`, and `text` (the tweet itself).

### 12. Re-verify shape and preview
```python
twitter_data.shape
twitter_data.head()
```
Confirms the reload worked and columns are now properly labeled.

### 13. Check for missing values
```python
twitter_data.isnull().sum()
```
Verifies there are no null/missing values in any column — important before running text processing on the `text` column.

### 14. Check label distribution
```python
twitter_data['target'].value_counts()
```
Shows how many tweets fall into each sentiment class. In the raw Sentiment140 dataset, labels are `0` (negative) and `4` (positive).

### 15. Normalize labels
```python
twitter_data.replace({'target':{4:1}}, inplace=True)
```
Converts label `4` → `1`, so the target column becomes a clean binary label: `0` = negative, `1` = positive.

### 16. Initialize the stemmer
```python
port_stem = PorterStemmer()
```
Creates a Porter Stemmer instance, which reduces words to their root form (e.g., "running" → "run") to reduce vocabulary size and improve model generalization.

### 17. Define the text-cleaning function
```python
def stemming(content):
  stemmed_content = re.sub('[^a-zA-Z]',' ',content)
  stemmed_content = stemmed_content.lower()
  stemmed_content = stemmed_content.split()
  stemmed_content = [port_stem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
  stemmed_content = ' '.join(stemmed_content)
  return stemmed_content
```
The core preprocessing pipeline for each tweet:
1. Removes everything except letters (numbers, punctuation, URLs, mentions, etc.)
2. Lowercases all text
3. Splits into individual words
4. Removes stopwords and stems each remaining word
5. Rejoins the cleaned words into a single string

### 18. Apply cleaning to the full dataset
```python
twitter_data['stemmed_content'] = twitter_data['text'].apply(stemming)
```
Runs the `stemming()` function on all 1.6M tweets, storing the cleaned text in a new column. This is the most computationally expensive step in the notebook.

### 19–20. Inspect the cleaned text
```python
twitter_data.head()
print(twitter_data['stemmed_content'])
```
Confirms the cleaning worked as expected by visually reviewing the new `stemmed_content` column.

### 21. Inspect the labels
```python
print(twitter_data['target'])
```
Displays the final binary target column.

### 22. Separate features and labels
```python
x = twitter_data['stemmed_content'].values
y = twitter_data['target'].values
```
Splits the DataFrame into `x` (input text) and `y` (sentiment labels) as NumPy arrays, ready for model training.

### 23–24. Inspect features and labels
```python
print(x)
print(y)
```
Quick sanity check of the extracted arrays.

### 25. Train/test split
```python
X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=2)
```
Splits the data into 80% training / 20% testing. `stratify=y` ensures both sets keep the same class balance as the full dataset. `random_state=2` makes the split reproducible.

### 26. Confirm split sizes
```python
print(x.shape, X_train.shape, X_test.shape)
```
Verifies the split proportions.

### 27–28. Inspect train/test sets
```python
print(X_test)
print(X_train)
```
Visual check of the split data — still raw text at this stage.

> ⚠️ **Note:** Before training, the text in `X_train`/`X_test` needs to be converted into numeric vectors. Add this step here:
> ```python
> vectorizer = TfidfVectorizer()
> X_train = vectorizer.fit_transform(X_train)
> X_test = vectorizer.transform(X_test)
> ```
> `fit_transform` is used on training data only (to avoid data leakage), and `transform` on test data, so both use the same vocabulary/weights learned from training.

### 29. Initialize the model
```python
model = LogisticRegression(max_iter=1000)
```
Creates a Logistic Regression classifier. `max_iter=1000` increases the iteration limit so the optimizer has enough steps to converge on this large dataset.

### 30. Train the model
```python
model.fit(X_train, Y_train)
```
Trains the model on the TF-IDF-vectorized training data and corresponding labels.

### 31. Evaluate on training data
```python
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, X_train_prediction)
print('accuracy score on the training data = ', training_data_accuracy)
```
Measures how well the model fits the data it was trained on.

### 32. Evaluate on test data
```python
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(Y_test, X_test_prediction)
print('accuracy score on the testing data = ', test_data_accuracy)
```
Measures how well the model generalizes to unseen data — the more meaningful metric of the two.

### 33. Import pickle
```python
import pickle
```
Imports Python's `pickle` module, used to serialize (save) the trained model to disk.

### 34. Save the trained model
```python
filename = 'trained_model.sav'
pickle.dump(model, open(filename, 'wb'))
```
Saves the trained Logistic Regression model to a file so it can be reused later without retraining.

### 35. Load the saved model
```python
loaded_model = pickle.load(open('/content/trained_model.sav', 'rb'))
```
Demonstrates loading the saved model back into memory — useful for deployment or later inference.

### 36. Test a single prediction
```python
new_tweet = X_test[300000]
actual_label = Y_test[300000]

prediction = model.predict(vectorizer.transform([new_tweet]))
print(prediction)

if prediction[0] == 0:
  print('negative tweet')
else:
  print('positive tweet')
```
Picks one tweet from the test set and runs it through the model to predict its sentiment, printing a human-readable label.

### 37. Visualize sentiment distribution
```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,4))
sns.countplot(x=twitter_data['target'], palette='viridis')
plt.title("Distribution of Sentiment Labels")
plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
plt.ylabel("Tweet Count")
plt.show()
```
Plots a bar chart showing how many tweets are negative vs. positive — confirms the dataset is balanced.

### 38. Visualize tweet length distribution
```python
twitter_data['text_length'] = twitter_data['text'].apply(len)

plt.figure(figsize=(10,4))
plt.hist(twitter_data['text_length'], bins=100, color='skyblue')
plt.title("Tweet Length Distribution")
plt.xlabel("Tweet Length (Characters)")
plt.ylabel("Frequency")
plt.xlim(0, 200)
plt.show()
```
Adds a column for character length of each tweet, then plots a histogram to understand typical tweet length in the dataset.

### 39. Generate a word cloud
```python
from wordcloud import WordCloud

all_words = ' '.join(twitter_data['stemmed_content'])
wordcloud = WordCloud(width=1200, height=600, background_color='white').generate(all_words)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Most Frequent Words in Tweets")
plt.show()
```
Combines all cleaned tweet text into one large string and generates a word cloud, visually highlighting the most frequently occurring words across the dataset.

---

## 🐛 Known Issues / Fixes Applied

- Added a missing **TF-IDF vectorization** step (imported but originally unused) before model training.
- Fixed an **undefined `test_data_accuracy`** variable by adding the test-set evaluation step.
- Fixed a **mismatched index bug** in the single-prediction cell (`X_test[300000]` vs `Y_test[30000]`) so the tweet and its label correspond correctly.
- Renumbered a duplicate cell label.

## 🚀 Future Improvements

- Compare Logistic Regression against other models (Naive Bayes, SVM, or a fine-tuned transformer like BERT)
- Add cross-validation instead of a single train/test split
- Build a simple web app (Streamlit/Flask) for live tweet sentiment prediction
- Add a confusion matrix and classification report for deeper evaluation

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
