# Health Document De-identification Pipeline

Reads a Word (`.docx`) health document, classifies its type, then uses a
second local LLM to de-identify (replace real PHI with realistic fake data)
and paraphrase it into a synthetic clinical note — iterating the prompt
until the result is dissimilar enough from the original yet still
recognizable as a clinical note.

## Setup

1. Install and start [Ollama](https://ollama.com), then pull two models —
   one for classification, one for generation (different models so each
   step is evaluated independently):

   ```bash
   ollama pull qwen2.5:7b-instruct     # step 2: classification
   ollama pull llama3.1:8b-instruct    # step 3: de-identify + paraphrase
   ollama serve                        # if not already running
   ```

   Any Ollama-hosted instruct model works for either role (e.g.
   `mistral:7b-instruct`, `gemma2:9b`, `qwen2.5:14b-instruct`) — swap via
   `--classify-model` / `--generate-model`.

2. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python make_sample_docx.py sample_clinical_note.docx   # optional test input
python deidentify_pipeline.py sample_clinical_note.docx deidentified_note.docx
```

Optional flags: `--classify-model`, `--generate-model`, `--max-iterations`.

## How it works

1. **Read** — `python-docx` extracts paragraph and table text from the
   input `.docx`.
2. **Classify** — the classification model labels the document as one of:
   clinical note, hospital discharge summary, radiology/pathology report,
   patient email/message, health insurance claim, or lab report.
3. **De-identify + paraphrase** — a prompt (built from the original text
   plus a regex-based PHI hint list: emails, phone numbers, SSNs, dates,
   MRNs, ZIP codes) asks the generation model to detect PHI, substitute
   fake-but-realistic data, and paraphrase the note while keeping standard
   clinical-note sections and facts intact.
4. **Evaluate** — TF-IDF cosine similarity and BLEU score are computed
   between original and generated text; the generated text is
   re-classified to confirm it is still a "clinical note".
5. **Print** — the exact prompt and generated text are printed each
   iteration.
6. **Escalate** — if similarity is too high (not enough paraphrasing/PHI
   removed) or too low / off-type (lost clinical content), the prompt is
   strengthened accordingly for the next attempt.
7. **Repeat** — up to `--max-iterations` (default 5); the closest attempt
   is saved even if the threshold is never met.

## Thresholds (tunable constants in `deidentify_pipeline.py`)

- `COSINE_LOW` / `COSINE_HIGH` (default 0.30–0.70): the generated note must
  fall in this band — different enough to no longer resemble the original
  identifiable text, but not so different that it stops being the same
  clinical note.
- `BLEU_MAX` (default 0.40): caps verbatim n-gram overlap, guarding against
  insufficient paraphrasing (and residual PHI carried over word-for-word).

These are heuristics, not a HIPAA Safe Harbor guarantee — always have a
qualified reviewer check real de-identified output before use.
