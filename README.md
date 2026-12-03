# Hinglish Sentiment Analysis Using Deep Learning and Transformer Models

This project classifies a Hinglish sentence as **positive**, **negative**, or **neutral**. Hinglish is Hindi and English mixed in one sentence and written in Roman letters. The notebooks go from setup through training, test evaluation, and robustness testing.

## What you run today

Open this file in Google Colab and run every cell from top to bottom:

`notebooks/01_setup.ipynb`

Colab is a free website that runs Python on a Google computer. A free Google account is enough. The notebook explains each step in beginner language, then runs it.

1. Go to [https://colab.research.google.com](https://colab.research.google.com) and sign in.
2. Choose **File → Upload notebook** and upload `01_setup.ipynb`.
3. Choose **Runtime → Change runtime type → T4 GPU → Save**. This turns on a free NVIDIA graphics chip.
4. Choose **Runtime → Run all**.
5. When Google asks for permission to open Drive, allow it with the same Google account.

The first run can take a few minutes because Colab downloads the libraries.

You can also upload the whole project folder to Google Drive, then open the notebook from Drive. The notebook still works if you upload only the `.ipynb` file.

## Project structure

```text
hinglish-sentiment-analysis/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train.csv
│   ├── validation.csv
│   ├── test.csv
│   └── robustness_test.csv
│
├── notebooks/
│   ├── 01_setup.ipynb
│   ├── 02_dataset_collection.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_preprocessing.ipynb
│   ├── 05_xlmr_training.ipynb
│   ├── 06_muril_training.ipynb
│   ├── 07_mbert_training.ipynb
│   ├── 08_evaluation.ipynb
│   └── 09_robustness_testing.ipynb
│
├── models/
│   ├── xlmr/
│   ├── muril/
│   └── mbert/
│
├── results/
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   ├── robustness_comparison.png
│   └── evaluation_report.csv
│
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
└── README.md
```

`data/train.csv`, `data/validation.csv`, and `data/test.csv` are the stratified split. `data/robustness_test.csv` is the paired robustness file. `models/xlmr`, `models/muril`, and `models/mbert` are the three saved fine-tunes. The reusable code lives in `src/hinglish_sentiment/`, and `scripts/` has the same steps as the notebooks.

The four files under `results/` are written when test evaluation and robustness scoring finish. They are not placeholders. Until those runs complete, that folder stays empty. Detailed tables and charts also stay in `outputs/`.

Open the interface with:

```bash
streamlit run app/streamlit_app.py
```

The three classes are stored in `src/hinglish_sentiment/config.py`:

| Label | Number | Meaning |
| --- | --- | --- |
| negative | 0 | The writer is unhappy, angry, or disappointed. |
| neutral | 1 | The writer states a fact, with no clear emotion. |
| positive | 2 | The writer is happy, grateful, or pleased. |

A neural network calculates with numbers, so each class name also has a number. The number is only a code. It does not mean that positive is "greater than" negative.

## Python on your own computer

Colab already has Python. You do not need a local install to do this step.

If you want the same libraries on this Mac:

```bash
cd ~/Desktop/hinglish-sentiment-analysis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

A virtual environment (the `.venv` folder) keeps these libraries inside this project. `source .venv/bin/activate` selects that folder until you close the terminal.

Current PyTorch supports Python 3.11 through 3.14. This computer already has a compatible Python. If `pip` reports that it cannot find `torch`, use the Colab notebook, which supplies its own Python.

On a Mac, a successful GPU check says `mps`. That is the Apple graphics chip. In Colab, a successful GPU check says `cuda`. That is NVIDIA's software layer, which is what the free T4 GPU uses.

## Libraries

Every library below is free and open source. `pip` installs them. You do not need an API key.

| Library | Role in this project |
| --- | --- |
| **PyTorch** | Stores numbers in tensors and runs the neural network. A tensor is a grid of numbers, like a NumPy array, that can live on a GPU. Today it only answers "is a GPU available?" |
| **Transformers** | Hugging Face code for pretrained language models. A pretrained model has already learned language from a large amount of text. Later we adapt one model to our three classes. That step is called fine-tuning. |
| **Datasets** | Hugging Face code for loading public text datasets. Later it can download a ready-made Hinglish sentiment dataset. |
| **Pandas** | Tables. One row is one sentence. The columns are the text and the label. It reads and writes CSV files. |
| **NumPy** | Fast lists of numbers. Pandas and the charts use it. |
| **Scikit-learn** | Turns class names into numbers and, later, splits data and scores the model with accuracy and F1. |
| **Matplotlib** | Draws and saves charts. |
| **Seaborn** | Draws a clean bar chart with a short command. It uses Matplotlib underneath. |
| **NLTK** | Splits a sentence into words so you can look at it. The transformer model will bring its own tokenizer later. |

The notebook imports each library and prints its version, so you can see that the install worked.

## GPU

Training a transformer is a very large amount of arithmetic. A GPU does that arithmetic in parallel, so training finishes much sooner.

The notebook:

1. Asks PyTorch whether an NVIDIA GPU is visible (`torch.cuda`).
2. On a Mac, asks whether Apple's GPU is visible (`mps`).
3. Uses the CPU when neither GPU is visible.
4. Places a tensor of three numbers on that device.

If Colab prints `cpu`, the runtime is still on the CPU. Choose **Runtime → Change runtime type → T4 GPU**, then run the GPU cell again. A free T4 is shared capacity, so once in a while Google has none free. The setup still succeeds on a CPU.

## Google Drive

A Colab session is a temporary computer.

- `/content` is that computer's disk. Google deletes it when the session ends. A session ends when you close it, when it sits idle, or when the free time limit is reached.
- Google Drive is storage tied to your Google account. A free account includes **15 GB**, shared by Drive, Gmail, and Photos. Files stay there until you delete them.
- Mounting Drive attaches that storage to the Colab machine at `/content/drive`.
- `MyDrive` is the same **My Drive** you see at [https://drive.google.com](https://drive.google.com).

The notebook creates this permanent folder:

`/content/drive/MyDrive/hinglish-sentiment-analysis`

Put datasets, this project, charts, and future model files there. Drive is slower than `/content`. During a later training run, a useful pattern is to copy the dataset onto `/content`, train, then copy the finished model back to Drive. Today the notebook only creates the folders.

The mount command opens a Google permission prompt. Allow it for the account that should store the project. Set `USE_GOOGLE_DRIVE = False` in that cell if you want the temporary Colab disk instead.

Keep passwords and private keys out of the notebook and out of the Drive project folder.

## Collect the labeled datasets

`notebooks/02_dataset_collection.ipynb` explains the licenses and file formats. The command that builds the table is:

```bash
python3 scripts/collect_datasets.py
```

It keeps three CC BY 4.0 releases whose files already contain Positive, Negative, and Neutral labels:

- SemEval-2020 Task 9 SentiMix Hinglish, Zenodo DOI `10.5281/zenodo.3974927`
- `shae2977/hinglish-youtube-sentiments-dataset`
- Mendeley `Hinglish_dataset`, DOI `10.17632/wtp7htm3ss.1`

The combined file is `data/processed/hinglish_sentiment.csv`. Its required columns are `text` and `sentiment`. `source`, `split`, `source_id`, and `license` stay beside them so each row can be traced. The six lesson sentences in `sample_sentences.csv` stay out of that file.

## Explore the combined CSV

`python3 scripts/explore_dataset.py` reads `data/processed/hinglish_sentiment.csv` and writes the report figures to `outputs/figures/eda/`. It does not change the CSV. The numbers behind the figures are in `outputs/eda/eda_summary.json`.

## Preprocess the text

`python3 scripts/preprocess_text.py` reads the combined CSV and writes `data/processed/hinglish_sentiment_preprocessed.csv`. The source file is not edited. Cleaning removes URLs, real HTML tags, control characters, and repeated spaces. Emoji, punctuation, negation, and Romanized Hindi stay in the text.

## Split the cleaned data

`python3 scripts/split_dataset.py` reads `hinglish_sentiment_preprocessed.csv` and writes the stratified split. The same files are available as `data/train.csv`, `data/validation.csv`, and `data/test.csv`. The split is 70/15/15, stratified by sentiment, with `random_state=42`. Equivalent sentences stay in one split. The test file is not used to train or tune.

## Fine-tune XLM-RoBERTa

`python3 scripts/train_xlmr.py` loads those three CSVs and fine-tunes the free model `FacebookAI/xlm-roberta-base` with Hugging Face Trainer. It learns from `train.csv` only. After each epoch it scores `validation.csv` and keeps the epoch with the lowest validation loss. `test.csv` is loaded so its size can be checked, then it is left unused.

The requested batch size is 8 and the learning rate is `2e-5`, for 3 epochs, with sentences truncated at 128 tokens. On a 16 GB Mac the script processes 4 sentences at a time and adds two steps together, so each weight update still sees 8 sentences. A free Colab T4 uses 8 sentences per step. The saved model and tokenizer are written to `models/xlmr` (the same folder as `models/xlm-roberta-hinglish`). The loss chart is `outputs/figures/training/xlmr_loss.png`. If a checkpoint exists and the 3 epochs are not finished, the same command continues that run.

## Fine-tune MuRIL and mBERT

These two commands use the same train, validation, and test CSVs, the same 3 epochs, learning rate `2e-5`, effective batch size 8, and 128-token limit. Each model uses its own tokenizer. Validation loss chooses the saved epoch. The test CSV is loaded and not scored.

```bash
python3 scripts/train_muril.py
python3 scripts/train_mbert.py
```

MuRIL (`google/muril-base-cased`) is saved to `models/muril`. Multilingual BERT (`google-bert/bert-base-multilingual-cased`) is saved to `models/mbert`.

`python3 scripts/train_all_comparable.py` runs XLM-RoBERTa, then MuRIL, then mBERT, then the comparison. `python3 scripts/compare_models.py` reads the three training reports and writes `outputs/training/architecture_comparison.json`. It does not train a model and does not invent a missing score.

## What this step leaves for later

- A final score on `test.csv`, only after training and tuning are finished.

## Check the folder without Colab

From this folder, before you install anything:

```bash
python3 scripts/check_environment.py
```

The script prints your Python version and the list of libraries still to install. After you install them, the same command prints versions, the GPU or CPU it selected, and the project folders.

by-- MANYA SHUKLA 2026 