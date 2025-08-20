
import argparse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english", help="Hugging Face model id or local path to your fine-tuned model")
    ap.add_argument("--text", required=True, help="Text to classify")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)

    inputs = tok(args.text, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().tolist()
    label_idx = int(torch.argmax(logits, dim=-1).item())
    label = "POSITIVE" if label_idx == 1 else "NEGATIVE"
    print({"label": label, "probs": probs})

if __name__ == "__main__":
    main()
