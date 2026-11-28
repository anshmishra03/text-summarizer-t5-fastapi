# Text Summarizer App

Turns long chat conversations into short summaries. It uses a T5 model I fine-tuned on dialogue data, with a FastAPI backend and a simple web page on top.

The summaries are abstractive. The model doesn't copy sentences from the chat, it writes new ones.

## Example

Input:

```
Amanda: I baked cookies. Do you want some?
Jerry: Sure! What kind?
Amanda: Chocolate chip. I'll bring them to the office tomorrow.
```

Output:

```
Amanda baked chocolate chip cookies and will bring them to the office for Jerry tomorrow.
```

## How it works

1. You paste a conversation into the web page and click Summarize.
2. JavaScript sends a POST request to `/summarize/` with the text as JSON.
3. Pydantic checks that the request is in the right format.
4. The text is cleaned with regular expressions and turned into tokens by the T5 tokenizer.
5. `model.generate()` writes the summary using beam search (4 beams, max length 150).
6. The tokens are decoded back to text and returned as JSON, and the page shows the summary.

## Model

- Base model: `t5-small`, an encoder-decoder Transformer with about 60.5 million parameters
- Fine-tuned on SAMSum, a dataset of chat conversations with human-written summaries
- Trained on Google Colab (GPU), weights saved in safetensors format
- Weights: https://huggingface.co/anshmishra03/t5-small-dialogue-summarizer
- Runs on Apple GPU (MPS) if available, then CUDA, then CPU

## Tech stack

Python, PyTorch, Hugging Face Transformers, SentencePiece, safetensors, FastAPI, Uvicorn, Pydantic, Jinja2, HTML, CSS and JavaScript

## Project structure

```
.
├── app.py                 FastAPI backend (model loading, summarizing, routes)
├── index.html             web page
├── requirements.txt
└── saved_summary_model/   not in this repo, download it from Hugging Face
```

## Run it locally

1. Download or clone this repo.
2. Install the libraries: `pip install -r requirements.txt`
3. Download all the files from the [Hugging Face repo](https://huggingface.co/anshmishra03/t5-small-dialogue-summarizer) and put them in a folder called `saved_summary_model` next to `app.py`.
4. Start the server from the project folder: `uvicorn app:app --reload`
5. Open http://127.0.0.1:8000

Run `uvicorn` from the project folder. If you run it from somewhere else, it can't find the `app` module.

## API

- `GET /` serves the web page
- `POST /summarize/` takes `{"dialogue": "..."}` and returns `{"summary": "..."}`
- `GET /docs` opens the Swagger documentation FastAPI generates

## Why the model isn't in this repo

`model.safetensors` is about 242 MB, which is over GitHub's file size limit. So the code is here and the weights are on Hugging Face.

## What I want to add next

- Deploy it on Hugging Face Spaces or Render
- Add a Docker setup
- Measure summary quality with ROUGE scores
- Let the user pick a summary length (short, medium, long)
- Handle very long conversations by splitting them into chunks

## Author

Ansh Mishra | [LinkedIn](https://www.linkedin.com/in/ansh-mishra-ece) | [GitHub](https://github.com/anshmishra03)
