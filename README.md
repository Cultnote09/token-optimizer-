# Token Optimizer

An AI-powered prompt analysis and token optimization tool that helps developers reduce LLM token consumption, estimate API costs, improve prompt quality, and compare different language models.

## ✨ Features

- **Token Counter:** Count tokens using model-specific tokenizers.
- **Prompt Analyzer:** Identify redundant instructions, vague language, contradictions, and structural issues.
- **Prompt Optimizer:** Improve prompts using Light, Balanced, Aggressive, and Quality-First modes.
- **Cost Calculator:** Estimate API costs using input, output, and cached token pricing.
- **Model Comparison:** Compare token counts across supported LLM tokenizers.
- **Token Breakdown:** Analyze token usage across different prompt sections.
- **Synthetic Dataset Generator:** Generate test prompts for evaluating optimization.
- **Dry-Run Testing:** Compare original and optimized prompts using the same model and test inputs.
- **Prompt Quality Scoring:** Evaluate prompt clarity, structure, specificity, and reliability.
- **VS Code Extension:** Analyze and enhance selected prompts directly in VS Code.

## 🛠️ Tech Stack

- Python 3.11+
- Streamlit
- FastAPI
- Tokenizers: Tiktoken, Transformers, Google GenAI (optional)
- Google Gemini API
- OpenAI-compatible APIs
- Pydantic

## 🚀 Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd "token analysis and design"
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys (Optional)

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Add your preferred API credentials to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
```

Never commit your `.env` file or expose API keys in frontend code.

## ▶️ Run the Application

### Streamlit Dashboard

```bash
streamlit run app.py
```

### Web Application

```bash
python -m webapp.server
```

Open:

`http://127.0.0.1:8000`

### VS Code Extension

The VS Code extension is available in:

`vscode-extension/`

It provides commands to analyze and enhance selected prompts. The web application server must be running.

Refer to `vscode-extension/README.md` for installation instructions.

## 📊 Application Modules

| Module | Function |
|---|---|
| Prompt Analyzer | Analyze prompt quality and identify issues |
| Cost Calculator | Estimate LLM API costs |
| Token Breakdown | Analyze token usage by section |
| Model Comparison | Compare token counts across models |
| Dataset Analysis | Test prompts using synthetic datasets |
| Prompt Optimizer | Generate improved prompt versions |
| Dry-Run Testing | Compare original and optimized outputs |

## 🤖 Supported Models and Tokenizers

| Provider | Supported models / tokenizer |
|---|---|
| OpenAI | Models supported by configured Tiktoken encodings |
| Qwen | Qwen2.5-0.5B-Instruct tokenizer |
| Google Gemini | Optional experimental local tokenizer |
| Anthropic Claude | Local token counting unavailable |

Actual model availability and pricing depend on provider configurations.

## 🧪 Synthetic Dataset Generation

Generate synthetic prompts for testing:

```bash
python -m src.dataset_generator --count 3000 --seed 42 --csv
```

Generated datasets include coding, technical questions, data analysis, summarization, long instructions, repeated instructions, RAG prompts, and conversation history.

## 🧮 Token Counting from Terminal

```bash
python -m src.cli count --model gpt-4o-mini --text "Hello"
```

Estimate API costs:

```bash
python -m src.cli cost --model gpt-4o-mini --input-tokens 1000 --output-tokens 200
```

## ⚠️ Important Notes

- Token counts are generated using model-specific tokenizers where available.
- Local token counts are estimates of request usage, not provider-reported billing records.
- API pricing is maintained in `configs/model_pricing.json` and must be verified against current provider pricing.
- Gemini local tokenization is optional and experimental.
- Claude local token counting is not supported.
- Prompt optimization savings are estimates, not guaranteed reductions in actual API costs.
- Quality scores and dry-run evaluations use rule-based checks and heuristics; they do not guarantee semantic equivalence.
- API keys are optional unless you use LLM-powered rewriting.
- The prompt itself is not uploaded for local tokenizer operations.

## 🧪 Run Tests

```bash
python -m pytest
```

## 📁 Project Structure

```text
├── app.py
├── webapp/
├── vscode-extension/
├── configs/
│   └── model_pricing.json
├── src/
│   ├── tokenizer_service.py
│   ├── cost_calculator.py
│   ├── prompt_analyzer.py
│   ├── prompt_enhancer.py
│   ├── prompt_decomposer.py
│   ├── model_comparison.py
│   └── dataset_generator.py
├── tests/
├── data/
└── requirements.txt
```

## 🔮 Future Improvements

- Provider-reported token usage integration.
- Improved semantic prompt evaluation.
- Optional Claude and Gemini token-counting APIs.
- More advanced prompt rewriting and validation.
- Enhanced model and cost comparisons.

---

**Built to help developers write better prompts, reduce unnecessary token usage, and optimize LLM API costs.**

