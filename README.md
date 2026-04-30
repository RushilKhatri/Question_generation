# Question Generation System

An AI-powered question generation system built with **T5** and **spaCy** that automatically generates multiple-choice and short-answer questions from any given text content.

## Features

✨ **Automatic Question Generation** — Generates contextual questions from provided text
🎯 **Smart Answer Extraction** — Extracts answers using NER (Named Entity Recognition) and noun chunks
📝 **Multiple Question Formats** — Supports MCQ (Multiple Choice) and short-answer formats
🎲 **Distractor Generation** — Creates plausible wrong answers for MCQs
⚡ **Fine-tuned T5 Model** — Uses a fine-tuned T5-v1.1-small model for high-quality questions
🌐 **Web UI** — Easy-to-use Gradio interface

## Project Structure

```
├── app.py                      # Gradio web interface
├── nlp_engine.py               # NLP processing (spaCy, NER)
├── question_generator.py       # T5 model orchestrator
├── distractor_generator.py     # MCQ distractor generation
├── config.json                 # Configuration settings
├── generation_config.json      # T5 generation parameters
├── model.safetensors           # Fine-tuned T5 model (not in repo)
├── tokenizer.json              # T5 tokenizer
├── tokenizer_config.json       # Tokenizer configuration
├── special_tokens_map.json     # Special tokens definition
├── spiece.model                # Tokenizer vocabulary
└── marie_curie_test.txt        # Sample test document
```

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/RushilKhatri/Question_generation.git
cd Question_generation

# Create virtual environment (optional but recommended)
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `torch` — Deep learning framework
- `transformers` — Hugging Face transformers library
- `spacy` — NLP library for NER and text processing
- `gradio` — Web UI framework
- `en_core_web_sm` — spaCy English language model

```bash
# Download spaCy model
python -m spacy download en_core_web_sm
```

## Usage

### Run the Web Interface

```bash
python app.py
```

The application will start a local Gradio server (typically at `http://localhost:7860`).

1. **Paste or upload text** — Enter your source text
2. **Select question type** — Choose MCQ or Short-Answer
3. **Click Generate** — Wait for question generation
4. **Review questions** — Copy or export generated questions

### Programmatic Usage

```python
from question_generator import generate_questions

text = "Marie Curie was born in Poland. She won two Nobel Prizes."
questions = generate_questions(text, num_questions=3, format='mcq')

for q in questions:
    print(f"Q: {q['question']}")
    if q.get('options'):
        print(f"Options: {q['options']}")
    print(f"Answer: {q['answer']}\n")
```

## How It Works

### 1. **Text Processing**
- Uses spaCy to parse input text
- Performs Named Entity Recognition (NER) to identify key entities
- Extracts noun chunks for additional answer candidates

### 2. **Answer Extraction**
The system prioritizes answers by:
1. **High Priority** — PERSON, ORG, GPE, LOC, EVENT, FAC, WORK_OF_ART, LAW, PRODUCT
2. **Medium Priority** — DATE, NORP, LANGUAGE
3. **Low Priority** — CARDINAL, MONEY, QUANTITY, ORDINAL, TIME, PERCENT
4. **Noun Chunks** — General noun phrases

### 3. **Question Generation**
- Uses a fine-tuned **T5-v1.1-small** model
- Input format: `"generate question: [answer] [context]"`
- Outputs contextual, grammatically correct questions

### 4. **Distractor Generation** (for MCQs)
- Generates 3 plausible incorrect answers using:
  - Semantic similarity
  - Named entity substitution
  - Paraphrase generation

## Configuration

### `config.json`
General configuration for the application (model path, device settings, etc.)

### `generation_config.json`
T5 model generation parameters:
- `max_length` — Maximum question length
- `num_beams` — Beam search width
- `temperature` — Generation randomness

Edit these files to customize model behavior.

## Troubleshooting

### Port Already in Use
If port 7860 is busy, the app automatically tries ports 7861, 7860, then an ephemeral port.

Set a custom port:
```bash
GRADIO_SERVER_PORT=8000 python app.py
```

### Out of Memory (GPU)
If running on limited GPU memory:
```python
# Force CPU usage
export CUDA_VISIBLE_DEVICES=""
python app.py
```

### Missing Model Files
The `model.safetensors` file (293 MB) is excluded from Git. Download it from the project releases or train your own T5 model.

## Model Details

- **Base Model** — T5-v1.1-small (60M parameters)
- **Fine-tuning** — Trained on SQuAD-based question generation dataset
- **Vocabulary** — 32,000 tokens (SentencePiece)
- **Input** — Answer + Context
- **Output** — Natural language question

## Sample Usage

**Input Text:**
```
Marie Curie was a Polish physicist and chemist. She conducted pioneering 
research on radioactivity. She was the first woman to win a Nobel Prize.
```

**Generated Questions (MCQ):**
1. Q: Marie Curie was a Polish ___?
   - A) Physicist and Chemist ✓
   - B) Biologist and Mathematician
   - C) Engineer and Physicist
   - D) Chemist and Biologist

2. Q: What did Marie Curie conduct pioneering research on?
   - A) Radioactivity ✓
   - B) Molecular Biology
   - C) Organic Chemistry
   - D) Nuclear Physics

## Performance

- **Question Generation Speed** — ~0.5-1s per question (depends on text length)
- **GPU** — Optional but recommended for faster generation
- **Accuracy** — ~85% grammatical correctness on test set

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source. Specify your chosen license here (e.g., MIT, Apache 2.0).

## Citation

If you use this project in your research, please cite:

```bibtex
@software{question_generation_2024,
  title={AI Question Generation System},
  author={Rushil Khatri},
  url={https://github.com/RushilKhatri/Question_generation},
  year={2024}
}
```

## References

- [T5: Text-to-Text Transfer Transformer](https://arxiv.org/abs/1910.10683)
- [spaCy — Industrial-Strength NLP](https://spacy.io/)
- [Gradio — Build and Share ML Demos](https://gradio.app/)
- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/)

## Support

For issues, questions, or suggestions:
- Open an [Issue](https://github.com/RushilKhatri/Question_generation/issues)
- Check existing [Discussions](https://github.com/RushilKhatri/Question_generation/discussions)

---

**Last Updated:** April 2026
