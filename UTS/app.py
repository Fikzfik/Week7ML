from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# --- Load dataset ---
data = pd.read_csv("drug.csv")
X = data[["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]]
y = data["Drug"]
X = pd.get_dummies(X, drop_first=True)

# --- Train Model ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf = DecisionTreeClassifier(criterion="entropy", max_depth=4)
clf.fit(X_train, y_train)

# --- Generate decision tree image ---
def save_tree_image():
    plt.figure(figsize=(12,8))
    plot_tree(clf, feature_names=X.columns, class_names=clf.classes_, filled=True)
    if not os.path.exists("static"):
        os.mkdir("static")
    plt.savefig("static/tree.png")
    plt.close()

save_tree_image()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    age = int(request.form["age"])
    sex = request.form["sex"]
    bp = request.form["bp"]
    chol = request.form["chol"]
    na_to_k = float(request.form["na_to_k"])

    # Buat dataframe input
    input_df = pd.DataFrame([[age, sex, bp, chol, na_to_k]],
                            columns=["Age","Sex","BP","Cholesterol","Na_to_K"])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=X.columns, fill_value=0)

    prediction = clf.predict(input_df)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
