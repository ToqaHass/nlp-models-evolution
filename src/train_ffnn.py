
import argparse, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with columns text,label")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

    vec = CountVectorizer(max_features=20000)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=10, random_state=42)
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

if __name__ == "__main__":
    main()
