# Bangla Punctuation Restoration

An end-to-end deep learning project for restoring punctuation in Bangla text. The notebook in this repository compares several sequence-labeling and sequence-to-sequence models, including BiLSTM, BanglaBERT, mBERT, XLM-R, MuRIL, and BanglaT5.

The models predict punctuation markers for each input token, including:

- `O` - no punctuation
- `PERIOD` - danda (`।`)
- `COMMA` - comma (`,`)
- `QUESTION` - question mark (`?`)
- `EXCLAMATION` - exclamation mark (`!`)

## Project Structure

```text
Dataset/
  full_dataset_sentences.csv
  full_dataset_tokens.csv
Source Code/
  bangla-punctuation-restoration-allmodel.ipynb
Presentation PPT/
project_proposal.pdf
Latex Zip file.zip
```

## Dataset

The dataset contains sentence-level and token-level data split into `train`, `dev`, `test_news`, `test_ref`, and `test_asr`.

| Split | Sentences |
|---|---:|
| Train | 168,581 |
| Dev | 13,542 |
| Test (news) | 7,922 |
| Test (reference) | 1,596 |
| Test (ASR) | 1,313 |

After preprocessing, the notebook removes empty tokens and attached punctuation, filters short and long sentences, removes duplicate text, and prevents training/development/test leakage.

### `full_dataset_sentences.csv`

Contains the full sentence text and sentence-level metadata.

```csv
split,sentence_id,text,text_punctuated,end_label,n_tokens
train,0,পংক্তিহীন বাংলা বাক্য,পংক্তিবদ্ধ বাংলা বাক্য।,PERIOD,3
```

### `full_dataset_tokens.csv`

Contains one row per token and its punctuation label.

```csv
split,sentence_id,token,label
train,0,বাংলা,O
train,0,ভাষা,PERIOD
```

## Notebook

Open `Source Code/bangla-punctuation-restoration-allmodel.ipynb` to run the complete pipeline.

The pipeline includes:

1. Environment and dependency setup
2. Dataset loading and cleaning
3. Duplicate removal and leakage checks
4. Train, development, and test preparation
5. Model training and evaluation
6. Comparison of predictions across all tested models

## Models

| Model | Type |
|---|---|
| BiLSTM | Recurrent sequence labeling |
| BanglaBERT | Bangla-pretrained transformer |
| mBERT | Multilingual BERT |
| XLM-R | Multilingual RoBERTa |
| MuRIL | Multilingual representation for Indian languages |
| BanglaT5 | Seq2seq text generation |

## Requirements

- Python 3
- PyTorch
- Transformers
- SentencePiece
- pandas
- NumPy
- scikit-learn
- Matplotlib

For BanglaT5 text normalization, the notebook also installs the CSEBUETNLP normalizer package when available.

## Running the Project

The notebook is configured for Kaggle-style paths by default:

```text
/kaggle/input/datasets/linajannat/bangla-punctuation-restoration
/kaggle/working/bangla_punct
```

To run it locally, update `RAW_DIR` and `BASE` in the notebook configuration cell:

```python
RAW_DIR = "Dataset"
BASE = "bangla_punct"
```

Then install the main dependencies and start Jupyter:

```bash
pip install torch transformers sentencepiece pandas numpy scikit-learn matplotlib
jupyter notebook
```

Open `Source Code/bangla-punctuation-restoration-allmodel.ipynb` and run the cells from top to bottom.

## Evaluation

The notebook reports classification metrics and compares model performance using:

- Accuracy
- Precision
- Recall
- Macro and weighted F1-score
- Classification reports
- Confusion matrices

A GPU is recommended, especially for the full dataset and transformer-based models.
