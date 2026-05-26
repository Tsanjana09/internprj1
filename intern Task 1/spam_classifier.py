import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Dataset
data = {
    'message': [
        'Congratulations! You won a free lottery ticket',
        'Hey, are we meeting today?',
        'Claim your free reward now',
        'Please send the assignment',
        'Win cash prizes instantly',
        'Let us have lunch tomorrow'
    ],
    
    'label': [
        'spam',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham'
    ]
}

df = pd.DataFrame(data)

# Convert labels
df['label_num'] = df.label.map({
    'ham': 0,
    'spam': 1
})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'],
    df['label_num'],
    test_size=0.2,
    random_state=42
)

# TF-IDF
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

# Prediction
y_pred = model.predict(X_test_tfidf)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# New message prediction
new_message = ["You won a free ticket"]

new_message_tfidf = vectorizer.transform(new_message)

prediction = model.predict(new_message_tfidf)

if prediction[0] == 1:
    print("Spam Message")
else:
    print("Ham Message")