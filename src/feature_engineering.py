from sklearn.feature_extraction.text import TfidfVectorizer

def tfidf_features(train_text, test_text, stop_words):
    vectorizer = TfidfVectorizer(
        stop_words=list(stop_words),  
        ngram_range=(1, 2),
        max_features=15000
    )

    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    return X_train, X_test, vectorizer
