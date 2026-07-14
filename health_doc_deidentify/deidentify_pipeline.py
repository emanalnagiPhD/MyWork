"""
De-identification pipeline for health documents using local LLMs (Ollama).

Steps:
1. Read a .docx health document.
2. Classify its type with a local LLM.
3. Prompt a second, different local LLM to de-identify (replace PHI with
   realistic fake data) and paraphrase the document into a clinical note.
4. Score similarity between the original and generated document.
5. Print the prompt and the generated text.
6. If similarity falls outside the target band (or the document type
   drifted), escalate the prompt and retry.
7. Repeat until the similarity is within the target band and the
   generated document still classifies as a clinical note.

Requires a running local Ollama server (`ollama serve`) with two models
pulled, e.g.:
    ollama pull qwen2.5:7b-instruct      # classification (step 2)
    ollama pull llama3.1:8b-instruct     # de-identify + paraphrase (step 3)
"""

import argparse
import re
import sys
from dataclasses import dataclass, field
from typing import List, Optional

import requests
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

OLLAMA_URL = "http://localhost:11434/api/generate"

CLASSIFY_MODEL = "qwen2.5:7b-instruct"
GENERATE_MODEL = "llama3.1:8b-instruct"

DOCUMENT_TYPES = [
    "clinical note",
    "hospital discharge summary",
    "radiology/pathology report",
    "patient email/message",
    "health insurance claim",
    "lab report",
]

TARGET_TYPE = "clinical note"

# Similarity band: generated text must differ enough from the original
# (de-identified + paraphrased) but not so much that it stops being a
# faithful, same-type clinical note.
COSINE_LOW = 0.30
COSINE_HIGH = 0.70
BLEU_MAX = 0.40
MAX_ITERATIONS = 5

PHI_PATTERNS = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "date": re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"),
    "mrn": re.compile(r"\b(?:MRN|Medical Record(?: Number)?)[:#]?\s*\S+", re.IGNORECASE),
    "zip": re.compile(r"\b\d{5}(?:-\d{4})?\b"),
}


class OllamaError(RuntimeError):
    pass


def ollama_generate(model: str, prompt: str, temperature: float = 0.3) -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=300,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise OllamaError(
            "Could not reach Ollama at "
            f"{OLLAMA_URL}. Is `ollama serve` running and is model "
            f"'{model}' pulled (`ollama pull {model}`)?"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        raise OllamaError(f"Ollama returned an error for model '{model}': {exc}") from exc

    return resp.json()["response"].strip()


def read_docx(path: str) -> str:
    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    paragraphs.append(cell.text.strip())
    return "\n".join(paragraphs)


def write_docx(text: str, path: str) -> None:
    doc = Document()
    doc.add_heading("De-identified Clinical Note (synthetic data)", level=1)
    for block in text.split("\n"):
        if block.strip():
            doc.add_paragraph(block.strip())
    doc.save(path)


def scan_phi_hints(text: str) -> List[str]:
    hints = []
    for label, pattern in PHI_PATTERNS.items():
        for match in pattern.findall(text):
            hints.append(f"{label}: {match}")
    return hints


def classify_document(text: str, model: str = CLASSIFY_MODEL) -> str:
    options = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(DOCUMENT_TYPES))
    prompt = (
        "You are a medical document classifier. Classify the document below "
        f"into EXACTLY ONE of these categories:\n{options}\n\n"
        "Respond with ONLY the category name, exactly as written above, "
        "nothing else.\n\nDocument:\n\"\"\"\n" + text + "\n\"\"\""
    )
    raw = ollama_generate(model, prompt, temperature=0.0).strip().lower()
    for t in DOCUMENT_TYPES:
        if t in raw:
            return t
    return raw


@dataclass
class AttemptResult:
    prompt: str
    generated_text: str
    cosine: float
    bleu: float
    doc_type: str

    def passes(self) -> bool:
        return (
            COSINE_LOW <= self.cosine <= COSINE_HIGH
            and self.bleu <= BLEU_MAX
            and self.doc_type == TARGET_TYPE
        )

    def distance_from_target(self) -> float:
        band_center = (COSINE_LOW + COSINE_HIGH) / 2
        d = abs(self.cosine - band_center)
        if self.bleu > BLEU_MAX:
            d += self.bleu - BLEU_MAX
        if self.doc_type != TARGET_TYPE:
            d += 1.0
        return d


def tfidf_cosine(a: str, b: str) -> float:
    vectorizer = TfidfVectorizer().fit([a, b])
    vectors = vectorizer.transform([a, b])
    return float(cosine_similarity(vectors[0], vectors[1])[0][0])


def bleu(reference: str, candidate: str) -> float:
    ref_tokens = reference.split()
    cand_tokens = candidate.split()
    smoothing = SmoothingFunction().method4
    return sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing)


def build_prompt(
    original_text: str,
    phi_hints: List[str],
    previous: Optional[AttemptResult],
) -> str:
    hints_block = "\n".join(f"- {h}" for h in phi_hints) if phi_hints else "(none detected by pattern-matching)"

    escalation = ""
    if previous is not None:
        if previous.cosine > COSINE_HIGH or previous.bleu > BLEU_MAX:
            escalation = (
                "\nIMPORTANT: Your previous attempt was too close to the original "
                f"(cosine similarity {previous.cosine:.2f}, BLEU {previous.bleu:.2f}). "
                "Paraphrase MORE aggressively this time: reorder sections and sentences, "
                "replace wording with different clinical synonyms throughout, and vary "
                "sentence structure so that long runs of consecutive words no longer match "
                "the original, while keeping every clinical fact intact.\n"
            )
        elif previous.cosine < COSINE_LOW or previous.doc_type != TARGET_TYPE:
            escalation = (
                "\nIMPORTANT: Your previous attempt drifted too far from the original "
                f"(cosine similarity {previous.cosine:.2f}, classified as "
                f"'{previous.doc_type}'). You must keep the standard clinical note "
                "structure and section headers (Chief Complaint, History of Present "
                "Illness, Past Medical History, Medications, Physical Exam, Assessment, "
                "Plan) and retain every clinically relevant fact (diagnoses, symptoms, "
                "vital signs, medications, dosages, lab values, treatment plan), while "
                "still substituting fake identifying data.\n"
            )

    return (
        "You are a clinical documentation assistant. Below is a real clinical "
        "document. Perform these tasks:\n\n"
        "1. IDENTIFY all protected health information (PHI) / personally "
        "identifiable information (PII) in the text, including but not limited "
        "to: patient names, provider names, facility/hospital names, dates "
        "(birth dates, admission/discharge/visit dates), ages over 89, phone "
        "and fax numbers, email addresses, physical addresses, geographic "
        "subdivisions smaller than a state, medical record numbers, health "
        "plan/beneficiary/account numbers, license numbers, device "
        "identifiers, and URLs/IP addresses.\n"
        f"   Candidates flagged by pattern-matching (may be incomplete):\n{hints_block}\n\n"
        "2. REPLACE every piece of PHI you find with realistic but entirely "
        "fictitious substitute data (different name, a date shifted by a "
        "random offset, a fake MRN, a fake address, etc.). Do not leave any "
        "real identifying detail in place.\n\n"
        "3. PARAPHRASE the clinical content: vary the wording and sentence "
        "structure while preserving clinical meaning. The output must remain "
        "a CLINICAL NOTE with standard sections (Chief Complaint, History of "
        "Present Illness, Past Medical History, Medications, Physical Exam, "
        "Assessment, Plan) and must keep all clinically relevant facts "
        "(diagnoses, symptoms, vital signs, medications, dosages, lab "
        "values, treatment plan).\n"
        f"{escalation}\n"
        "Output ONLY the final de-identified, paraphrased clinical note text "
        "-- no explanations, no notes about what you changed.\n\n"
        'Original document:\n"""\n' + original_text + '\n"""'
    )


def run_pipeline(
    input_path: str,
    output_path: str,
    classify_model: str,
    generate_model: str,
    max_iterations: int,
) -> None:
    print(f"[1] Reading document: {input_path}")
    original_text = read_docx(input_path)

    print(f"[2] Classifying original document with '{classify_model}'...")
    original_type = classify_document(original_text, classify_model)
    print(f"    -> Document type: {original_type}")

    phi_hints = scan_phi_hints(original_text)

    best: Optional[AttemptResult] = None
    previous: Optional[AttemptResult] = None

    for iteration in range(1, max_iterations + 1):
        print(f"\n[3] Iteration {iteration}/{max_iterations}: building prompt for '{generate_model}'...")
        prompt = build_prompt(original_text, phi_hints, previous)

        generated_text = ollama_generate(generate_model, prompt)

        cos = tfidf_cosine(original_text, generated_text)
        bl = bleu(original_text, generated_text)
        gen_type = classify_document(generated_text, classify_model)
        result = AttemptResult(prompt, generated_text, cos, bl, gen_type)

        print("\n----- PROMPT USED -----")
        print(prompt)
        print("\n----- GENERATED TEXT -----")
        print(generated_text)
        print("\n----- METRICS -----")
        print(f"cosine similarity: {cos:.3f}  (target band: [{COSINE_LOW}, {COSINE_HIGH}])")
        print(f"BLEU score:        {bl:.3f}  (max allowed: {BLEU_MAX})")
        print(f"classified as:     {gen_type}  (target: {TARGET_TYPE})")

        if best is None or result.distance_from_target() < best.distance_from_target():
            best = result

        if result.passes():
            print(f"\n[4] Success on iteration {iteration}: similarity within threshold and type preserved.")
            write_docx(result.generated_text, output_path)
            print(f"[5] Saved de-identified document to: {output_path}")
            return

        previous = result
        print("    -> Outside target band or wrong type, escalating prompt and retrying.")

    print(
        f"\n[!] Reached max_iterations ({max_iterations}) without meeting the threshold. "
        "Saving the closest attempt."
    )
    write_docx(best.generated_text, output_path)
    print(f"    Saved best-effort document to: {output_path}")
    print(f"    Best metrics: cosine={best.cosine:.3f}, BLEU={best.bleu:.3f}, type={best.doc_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to the input .docx health document")
    parser.add_argument("output", help="Path to write the de-identified .docx document")
    parser.add_argument("--classify-model", default=CLASSIFY_MODEL, help="Ollama model used for classification")
    parser.add_argument("--generate-model", default=GENERATE_MODEL, help="Ollama model used for de-identification/paraphrasing")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = parser.parse_args()

    try:
        run_pipeline(
            args.input,
            args.output,
            args.classify_model,
            args.generate_model,
            args.max_iterations,
        )
    except OllamaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
