# Medical Transcription & SOAP Note Generation Pipeline

**Author:** Harwinder Singh | AI Automation Engineer  
**Stack:** Python, Faster-Whisper, Groq API, Jupyter

---

## Overview

A two-stage pipeline that:
1. **Part A** - Transcribes doctor audio dictation to text using Faster-Whisper locally.
2. **Part B** - Structures the transcript into a SOAP note using Groq-hosted Llama.
3. **Bonus** - Validates Subjective/Objective section boundaries with a regex logic check.

---

## Repository Structure

```text
medical_transcription_soap.ipynb   Main notebook
soap_pipeline.py                   Standalone Python script
transcript_raw.txt                 Raw transcription output
soap_note.json                     Structured SOAP note output
soap_note.md                       Structured SOAP note in Markdown
sample_dictation.mp3               Input audio file from assignment
.env                               Local API key config
.env.example                       Example env file
requirements.txt                   Python dependencies
README.md                          Instructions
```

---

## Installation

```bash
pip install -r requirements.txt
```

Optional on Linux/WSL if MP3 decoding fails:

```bash
sudo apt-get install ffmpeg
```

---

## Configuration

Paste your Groq API key into `.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

The model can be changed by editing `GROQ_MODEL`.

---

## Running the Pipeline

### Option 1: Jupyter Notebook

```bash
jupyter notebook medical_transcription_soap.ipynb
```

Run all cells in order.

### Option 2: Standalone Script

```bash
python soap_pipeline.py
```

---

## Model Choices & Rationale

### Part A - Speech-to-Text: Faster-Whisper `base.en`

| Decision | Rationale |
|---|---|
| Faster-Whisper | Local/open-source transcription with strong speed on CPU |
| `base.en` | Good balance of speed and accuracy for English dictation |
| `int8` compute | Lower memory usage and faster CPU inference |
| `beam_size=5` | Better decoding quality than greedy decoding |
| `vad_filter=True` | Removes silence and reduces hallucinated text |

For production, use a larger Whisper model such as `large-v3` on GPU for higher medical terminology accuracy.

### Part B - SOAP Structuring: Groq `llama-3.3-70b-versatile`

| Decision | Rationale |
|---|---|
| Groq API | Fast hosted LLM inference with simple API setup |
| `llama-3.3-70b-versatile` | Strong instruction following for structured extraction |
| `temperature=0` | More deterministic clinical documentation output |
| System prompt rules | Enforces separation of Subjective, Objective, Assessment, and Plan |
| JSON-only prompt | Produces output suitable for downstream EHR-style integration |

---

## Bonus: S/O Boundary Validation

The validation function checks for:
- subjective language in the Objective section
- objective/measurable terms in the Subjective section

It returns:

```json
{
  "passed": true,
  "violations": {
    "subjective_in_objective": [],
    "objective_in_subjective": []
  }
}
```

---

## Output Sample

See `soap_note.md` and `soap_note.json`.
