# NLP Models Evolution — From N‑grams to Transformers

A clean, portfolio‑ready project that shows a progression in NLP modeling for sentiment analysis:
1) **Bigram Language Model** (classical baseline)  
2) **Feedforward Neural Network** (bag‑of‑words)  
3) **BERT Fine‑Tuning** (modern transformers, Hugging Face)

## Why this project is strong
- Demonstrates **growth**: baseline → neural → transformer.
- Uses **industry tools** (Python, PyTorch, scikit‑learn, Hugging Face).
- Fully **reproducible** with notebooks and minimal scripts.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab  # or: jupyter notebook
```

Open the notebooks in `notebooks/` in order:
- `01_bigram_language_model.ipynb`
- `02_ffnn_sentiment.ipynb`
- `03_bert_sentiment.ipynb`

## Minimal scripts (optional)
- `src/train_ffnn.py` — Train a simple FFNN sentiment classifier on a CSV.
- `src/predict_bert.py` — Run a (fine‑tuned or public) BERT model on sample text.

## Data format
Provide a CSV like:
```csv
text,label
"This product is amazing!",1
"Worst purchase ever.",0
```

Put small samples in `data/`. Larger datasets should be kept outside the repo or git‑ignored.

## Results (placeholders — update with your runs)
- FFNN: ~80–85% accuracy on small review data.
- BERT: ~88–92% accuracy depending on dataset/epochs.

> After you run, replace these with your actual Accuracy / F1.

## Tech
Python 3.10+, PyTorch, scikit‑learn, Hugging Face Transformers, Pandas, NumPy, Jupyter

## License
MIT © 2025
