import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('stopwords')
from nltk.corpus import stopwords
import re

stop_words = set(stopwords.words('english'))

def preprocess(text):
   
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

def evaluate_answer(model_answer, student_answer):
   
    model_ans = preprocess(model_answer)
    student_ans = preprocess(student_answer)

   
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([model_ans, student_ans])

 
    sim_score = cosine_similarity(vectors[0], vectors[1])[0][0]

    
    model_keywords = set(model_ans.split())
    student_words = set(student_ans.split())
    common_keywords = model_keywords.intersection(student_words)
    coverage = len(common_keywords) / len(model_keywords) if model_keywords else 0

   
    missing_keywords = model_keywords - student_words

    if sim_score > 0.75 and coverage > 0.7:
        final_eval = "Excellent"
    elif sim_score > 0.5 and coverage > 0.5:
        final_eval = "Good"
    else:
        final_eval = "Needs Improvement"

    return {
        "similarity": round(sim_score, 2),
        "coverage": round(coverage, 2),
        "evaluation": final_eval,
        "missing_keywords": list(missing_keywords)
    }
