# Medical Transcription & SOAP Note Generation Pipeline

**Author:** Harwinder Singh | AI Automation Engineer  
**Stack:** Python · Faster-Whisper · Groq Llama 3.3-70B · Jupyter

---

## Overview

A two-stage, privacy-centric pipeline that:

1. **Part A — Speech-to-Text:** Transcribes a doctor's audio dictation into verbatim text using Faster-Whisper running fully locally (no audio leaves the machine)
2. **Part B — SOAP Structuring:** Converts the raw transcript into a structured SOAP note (JSON + Markdown) using Groq's Llama 3.3-70B at temperature=0
3. **Bonus — S/O Boundary Validation:** A regex-based logic check that flags subjective language in the Objective section and objective findings in the Subjective section

---

## Repository Structure

```
├── medical_transcription_soap.ipynb   ← Main notebook (run this)
├── soap_pipeline.py                   ← Standalone Python script
├── transcript_raw.txt                 ← Raw transcription from the provided audio
├── soap_note.json                     ← Structured SOAP note (JSON + validation report)
├── soap_note.md                       ← Structured SOAP note (Markdown)
├── sample_dictation.mp3               ← Provided audio file (assignment input)
├── requirements.txt                   ← Python dependencies
├── .env.example                       ← Example environment config
└── README.md                          ← This file
```

---

## Installation

```bash
pip install -r requirements.txt
```

On Linux/WSL, if MP3 decoding fails:

```bash
sudo apt-get install ffmpeg
```

---

## Configuration

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

---

## Running the Pipeline

### Option 1: Jupyter Notebook (recommended)

```bash
jupyter notebook medical_transcription_soap.ipynb
```

Run all cells in order (Kernel → Restart & Run All).

### Option 2: Standalone Script

```bash
python soap_pipeline.py
```

Both options produce the same three output files: `transcript_raw.txt`, `soap_note.json`, and `soap_note.md`.

---

## Model Choices & Rationale

### Part A — Speech-to-Text: Faster-Whisper `base.en`

| Decision | Rationale |
|---|---|
| **Faster-Whisper** over OpenAI Whisper | 4× faster on CPU via CTranslate2; same accuracy |
| **`base.en`** (English-only) | Lower WER on English medical speech; avoids multilingual hallucinations |
| **`int8` compute type** | Reduces memory usage with negligible accuracy loss |
| **`beam_size=5`** | More accurate than greedy decoding for medical terminology |
| **`vad_filter=True`** | Removes silence, preventing hallucinated tokens over quiet segments |
| **Local model** | Audio never leaves the machine — critical for HIPAA-adjacent workloads |

> For production: upgrade to `large-v3` on GPU for maximum accuracy on dense clinical dictation.

### Part B — SOAP Structuring: Groq `llama-3.3-70b-versatile`

| Decision | Rationale |
|---|---|
| **Groq API** | ~300 tokens/sec inference — near-local latency with hosted convenience |
| **`llama-3.3-70b-versatile`** | Strong instruction-following for complex structured extraction |
| **`temperature=0`** | Deterministic output — mandatory for clinical documentation |
| **System prompt** for boundary rules | Higher adherence than embedding rules in the user prompt |
| **JSON-only output** | Direct EHR integration without post-processing |
| **Negation preservation rule** | Explicit prompt instruction prevents "does not use X" becoming "uses X" |
| **Vitals fallback rule** | If vitals absent in transcript, outputs `Vitals: Not documented.` — never invents values |

> Local alternative: `Llama-3-8B-Instruct` via Ollama for fully air-gapped environments.

---

## Bonus: S/O Boundary Validation

After LLM generation, a regex pattern-matching check runs on the output to catch boundary leakage:

- Flags **subjective language** (`reports`, `denies`, `states`, `family history`, `medications`, etc.) found in the Objective section
- Flags **objective/measurable terms** (`blood pressure`, `palpation`, `crackles`, `BNP`, etc.) found in the Subjective section

Returns a structured validation report included in `soap_note.json`:

```json
{
  "passed": true,
  "violations": {
    "subjective_in_objective": [],
    "objective_in_subjective": []
  }
}
```

This acts as a safety net — even well-instructed models occasionally misplace a clause. In production, a failed check would trigger a retry loop or route to human review.

---

## Sample Output

Generated from `sample_dictation.mp3` (provided audio):

### S — Subjective
The patient reports pain on the outside of the right elbow, which started several months ago and has been getting worse. The pain is achy and sometimes sharp, especially with wrist movements, bending, or picking up heavy objects. The patient rates the pain as a 4 out of 10. The pain is worse with repetitive movements at work and improves with rest and ibuprofen. The patient has tried topical ointments, which helped a little. The patient has full range of motion in the arm and hand but is experiencing some difficulty with work due to the pain. The patient is otherwise healthy, with no other aches or pains, no numbness or tingling, and no other symptoms. The patient has a history of a C-section 17 years ago and is up to date on immunizations. The patient does not smoke, does not use marijuana, and drinks alcohol occasionally. The patient has no allergies and no family history of skeletal, muscular, neurological, or autoimmune issues.

### O — Objective
Vitals: Not documented. The patient's right elbow is not red, swollen, or misaligned. There is pain on palpation of the lateral aspect of the elbow. The patient experiences pain when extending the wrist with the elbow in full extension and when flexing the wrist with the elbow in full extension. There is no pain with flexion of the elbow, extension of the shoulder, pronation, or supination of the forearm.

### A — Assessment
The patient likely has lateral epicondylitis, also known as tennis elbow, due to repetitive strain at work and continuous contraction of the wrist extensor muscle group.

### P — Plan
The patient will modify activities at work to avoid repetitive movements, use a compression sleeve, continue taking NSAIDs for pain, and undergo physical therapy to increase mobility and strength in the arm. The patient can also apply ice to the affected area for pain and swelling. Follow-up will be necessary to monitor the patient's progress.

---

## Scaling Considerations

Ready to discuss in the technical interview:

1. **Throughput:** Replace single-file processing with a Celery + Redis queue and batch Whisper inference
2. **Model upgrade:** `large-v3` on GPU for production accuracy on dense medical dictation
3. **Speaker diarization:** Add `pyannote-audio` to separate doctor vs. patient speech before transcription
4. **EHR integration:** Map SOAP JSON to FHIR `DocumentReference` resource via `fhirclient`
5. **Monitoring:** Track WER on a held-out test set + per-section accuracy metrics
6. **Privacy:** Process on-premises; never route PHI through external APIs without a BAA in place