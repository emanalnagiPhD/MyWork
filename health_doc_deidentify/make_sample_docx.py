"""Generates a sample clinical note .docx for testing deidentify_pipeline.py."""

import sys

from docx import Document

SAMPLE_NOTE = """Chief Complaint: Patient John A. Smith (DOB 03/14/1965, MRN 00482913) presents with chest pain.

History of Present Illness: Mr. Smith is a 60-year-old male who reports substernal chest pressure that began this morning at his home at 452 Oak Ridge Lane, Springfield, IL 62704. He was seen by Dr. Angela Reyes at Springfield Memorial Hospital on 07/10/2026.

Past Medical History: Hypertension, type 2 diabetes mellitus, hyperlipidemia.

Medications: Metformin 500mg twice daily, Lisinopril 10mg daily, Atorvastatin 20mg nightly.

Physical Exam: BP 148/92, HR 88, RR 18, Temp 98.6F. Cardiovascular exam reveals regular rate and rhythm, no murmurs. Lungs clear to auscultation bilaterally.

Assessment: Atypical chest pain, likely musculoskeletal, rule out acute coronary syndrome.

Plan: Obtain ECG and troponin levels. Continue home medications. Follow up with Dr. Reyes in one week. Patient can be reached at (217) 555-0148 or john.smith1965@example.com."""


def main() -> None:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "sample_clinical_note.docx"
    doc = Document()
    doc.add_heading("Clinical Note", level=1)
    for para in SAMPLE_NOTE.split("\n\n"):
        doc.add_paragraph(para)
    doc.save(out_path)
    print(f"Sample document written to {out_path}")


if __name__ == "__main__":
    main()
