from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
import pandas as pd
app = Flask(__name__)
data = {
    "text": [
        "The government passed a new education bill",
        "Aliens landed in New York yesterday",
        "Scientists discovered a new species",
        "Celebrity adopts alien baby"
    ],
    "label": ["REAL", "FAKE", "REAL", "FAKE"]
}
df = pd.DataFrame(data)
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])
model = PassiveAggressiveClassifier()
model.fit(X, df['label'])
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        news = request.form["news"]
        vect = vectorizer.transform([news])
        prediction = model.predict(vect)[0]
    return render_template("index.html", prediction=prediction)
if __name__ == "__main__":
    app.run(debug=True)