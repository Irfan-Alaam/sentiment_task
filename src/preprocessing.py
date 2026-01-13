import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

NEGATIONS = {"not", "no", "nor", "never", "n't"}
stop_words = set(stopwords.words('english'))
stop_words=stop_words-NEGATIONS
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    tokens = nltk.word_tokenize(text)
    tokens = [
    lemmatizer.lemmatize(token)
    for token in tokens
    if token not in stop_words and len(token) > 2
    ]
    return ' '.join(tokens)