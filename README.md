# LLM Token Cost Analyzer

A local tool that counts tokens with a model's own tokenizer, estimates what a text request might cost, points out repeated text in a prompt, and can shorten the prompt with rule-based rewriting. An optional LLM rewrite runs only when you put an OpenAI-compatible key in `.env`. Savings are always estimates, because the app never runs the rewritten request.

Costs shown here are **estimates**. They are not invoices, and a local token count is not the usage number a provider reports after a call.

## What this project does now

A local prompt analyzer and token optimizer, with a web page and a VS Code extension.

- **Analysis**: live token count, cost estimate, rule-based quality score (0-100, eight weighted parts), clarity checks, filler and repeated text with suggested replacements, possible contradictions, vague phrases, context hints, structure labels, and prompt-injection checks.
- **Optimization**: four modes (Light, Balanced, Aggressive, Quality-First), a rule-based rewrite, and an optional LLM rewrite through Gemini or any OpenAI-compatible provider. It shows tokens before and after, reduction %, and quality before and after. Protected items (code, SQL, JSON, URLs, IDs, numbers, rules) are checked. A rewrite is rejected if it drops a protected item or is not shorter.
- **Testing**: synthetic test inputs in 12 categories, a dry run of the original and optimized prompt with the same model, temperature, and wrapper, rule-based response checks, provider-reported usage, latency, estimated cost, and a counts-only metrics monitor.
- **VS Code extension**: Analyze Selection and Enhance Selection in the editor right-click menu.
- **Privacy**: the prompt stays on this machine unless you use the LLM rewrite or the dry run. The API key stays in `.env` on the server.

Quality scores and dry-run checks come from fixed rules, not human review. Costs and savings are estimates, not actual provider bills.

## Results (measured)

- Unit tests: 91 passed (`python -m pytest`).
- Optimizer eval: 10/10 passed. Savings range from 8.3% (JSON) to 38.8% (boilerplate + code).
- Rule-based compressor on the 8 test prompts: 525 to 418 tokens, 107 tokens saved (20.4%). All 8 prompts got shorter. 0 protected items lost.
- Rule-based compressor on 24 generated synthetic prompts: 4509 to 4375 tokens (3.0% total saved). 12 of 24 prompts got shorter.
- LLM rewrite with Gemini (`gemini-3.5-flash-lite`) works when `GEMINI_API_KEY` is set in `.env`.

These numbers come from local tokenizers and are estimates, not provider invoices.

## The problem

LLM APIs bill by tokens, and the same paragraph is not the same number of tokens on every model. A prompt can also spend tokens on duplicated instructions, pasted-twice context, or a long chat history. Before you can reduce that spend, you need a count you can explain and a price you can trace back to a source.

## How tokenization works

A tokenizer splits text into token ids using a fixed vocabulary, usually with byte-pair encoding. The split depends on the vocabulary. English words often become one or a few tokens. Code, punctuation, and other languages often become more.

This app counts tokens by calling the tokenizer and taking the length of the id list. It does not divide character length by four, and it does not count words and call that a token count. If the right tokenizer cannot be loaded, the count is left blank.

Two scopes are kept separate:

| Scope | What it measures |
| --- | --- |
| Plain text | `encode(text)` for that tokenizer, without chat framing |
| API request | Plain text plus framing, and only when a published formula or a local chat template exists |

OpenAI chat framing, when you turn it on, follows the constants in [OpenAI's tokenizer cookbook](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) for the snapshots that page documents. `gpt-4o` uses the `gpt-4o-2024-08-06` constants and says so. `gpt-4.1` and `gpt-5` are not given those older constants, because the cookbook does not publish them for those ids. Guessing would look like a documented request size.

## How LLM API pricing works

Providers publish a price per million tokens, usually with different rates for input and output. Some also bill cached input (a cheaper re-read) and cache writes (often more expensive than a normal input token) as **parts of the input**, not as extra tokens on top of the full input count.

The estimate for one text request is:

```text
uncached = input_tokens - cached_input_tokens - cache_write_tokens
cost = (uncached * input_price
        + cached_input_tokens * cached_price
        + cache_write_tokens * cache_write_price
        + output_tokens * output_price) / 1_000_000
```

Money is calculated with `Decimal`, because rates such as `0.15` and `0.075` are not exact binary floats. Daily and monthly figures multiply that per-request estimate by the request counts you type. The month is not assumed to be 30 times the day.

## Token counts are not the bill

A provider can add message wrappers, tool schemas, images, audio, regional fees, or thinking tokens. Those may be absent from a local plain-text count. The app keeps `is_provider_reported` false for every local result. A future import of a provider usage object has a separate measurement label, `provider_reported`, and local counts are not allowed to use it.

Output length is also unknown until the provider answers. The output box starts at zero. A zero output cost means you have not supplied an output length. It does not mean the model is free.

## Tokenizers in this version

| Backend | Models | What "exact" means here |
| --- | --- | --- |
| `tiktoken` | OpenAI ids in the pricing file | Exact for that tiktoken encoding. Not a billed usage field. |
| `transformers` | `Qwen/Qwen2.5-0.5B-Instruct` | Exact for that repo's tokenizer files, without special tokens. Not a hosted bill. |
| `google_genai_local` | Gemini ids | Used only if the optional Google package is installed. Labeled experimental. |
| `unavailable` | Claude ids | No local tokenizer. The app will not borrow tiktoken or a character rule. |

The first OpenAI count may download a small public encoding file. The first Qwen count may download tokenizer files from the Hugging Face Hub. Model weights are not downloaded. The prompt is not uploaded. There is no local Hugging Face cache on a fresh machine until that first download.

Claude has an official token-count API. Calling it would send the prompt to Anthropic, so this app does not call it. Paste a count from Anthropic's own counter into the Cost Calculator if you need a Claude cost.

Google's local tokenizer is optional and text-only:

```powershell
.\.venv\Scripts\python.exe -m pip install "google-genai[local-tokenizer]"
```

If that package is missing, Gemini counts stay blank.

## Pricing configuration

Rates live only in [`configs/model_pricing.json`](configs/model_pricing.json). Each record has the provider, model id, currency, input and output price per million, optional cached-input and cache-write prices, a source URL, the date the page was checked, and notes.

The file checked into this project is a **snapshot recorded on 2026-10-11** from public pricing pages. It is a curated subset, not every model and not every tier. Standard short-context rates are stored. Long-context tiers, batch, flex, fast, and regional uplifts are not applied. The notes name the rate that was copied, including time-limited Gemini rates and the Anthropic cache-write window that was selected (5-minute writes; 1-hour writes are described in the notes and are not the stored write price).

The dashboard warns when a check date is more than 90 days old. That reminder does not mean the price changed. It means you should read the source URL again.

To change a rate, edit the JSON and keep prices as strings (`"0.15"`, not `0.15`). A JSON float is rejected so the file cannot silently store a binary approximation. Set `date_last_verified` to the day you checked. You can also type rates in the Cost Calculator. Those are labeled **user-provided** and are not written back to the file.

An `unpriced` model, such as the Qwen tokenizer entry, has no hosted rate because hosting prices differ. Empty is not treated as free.

## Install

Python 3.11 or newer.

```powershell
cd "C:\Users\pavni\Desktop\token analysis and design"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`transformers` may install a large PyTorch wheel on a clean machine. You still do not need to download an 8B model. On a machine that already has PyTorch, creating the virtual environment with `python -m venv .venv --system-site-packages` reuses that install.

Copy `.env.example` to `.env` only if you want the LLM rewrite or the dry run. Without a key, the app uses rules only.

## Run the app

From the project root, with the virtual environment active:

```powershell
streamlit run app.py
```

Or without activating:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Pages:

1. **Prompt Analyzer** — paste a prompt, count tokens, estimate one request, read findings, copy a report.
2. **Cost Calculator** — type token counts and rates. A comparison table on this page reuses those counts and says so.
3. **Token Breakdown** — count headings such as `## System instructions` and `## User task`, or type sections yourself. An unmarked paste stays one block.
4. **Model Comparison** — tokenizes the same text separately for each selected model.
5. **Dataset Analysis** — upload a UTF-8 CSV or generate synthetic prompts, then download a results CSV.

## Web page and VS Code extension

A separate local web app serves one page with three panels: Analysis, Optimization, and Testing. It also gives the JSON API for the VS Code extension.

```powershell
.\.venv\Scripts\python.exe -m webapp.server
```

Open `http://127.0.0.1:8000`. Set `PORT` to change the port. The server binds to `127.0.0.1` only.

API endpoints:

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/api/models` | Models, rates, and check dates from the pricing file |
| GET | `/api/examples` | Synthetic sample prompts |
| GET | `/api/health` | Server status, LLM availability, modes, and synthetic categories |
| POST | `/api/count` | Local token count for the live counter |
| POST | `/api/analyze` | Count tokens, estimate cost, list findings, build a report with `review` and `quality` |
| POST | `/api/enhance` | Rewrite the prompt and recount both versions |
| POST | `/api/optimize` | Mode-based optimization with before/after comparison |
| POST | `/api/synthetic` | Labeled synthetic test inputs (12 categories) |
| POST | `/api/dryrun` | Original vs optimized run with provider usage, latency, and checks |
| GET | `/api/metrics` | Recent run metrics (no prompt text stored) |

The VS Code extension lives in `vscode-extension/`. It adds **Token Analyzer: Enhance Selection** and **Token Analyzer: Analyze Selection** to the right-click menu. See `vscode-extension/README.md` for install steps. The extension needs the web app server running.

A single prompt can also be counted from the terminal:

```powershell
python -m src.cli count --model gpt-4o-mini --text "Hello"
python -m src.cli cost --model gpt-4o-mini --input-tokens 1000 --output-tokens 200
```

## Synthetic dataset

The generator writes labeled synthetic prompts. It does not write token counts, costs, or savings. Those are computed later.

```powershell
python -m src.dataset_generator --count 3000 --seed 42 --csv
```

The default output is `data/synthetic/prompts.jsonl`. The same seed and count always produce the same texts. Categories cover coding, technical questions, data analysis, summarization, long instructions, repeated instructions, retrieval-augmented prompts, and conversation history. Generated files are gitignored.

## Prompt Analyzer and Token Optimizer (web app)

The page at `http://127.0.0.1:8000` has three panels:

- **Analysis**: clarity checks, redundancy with original text and a suggested replacement, possible contradictions, vague phrases with measurable alternatives, context hints, structure labels, security/prompt-injection notes, and a rule-based quality score (0-100, weighted across eight dimensions).
- **Optimization**: four modes (`light`, `balanced`, `aggressive`, `quality_first`), an optional LLM rewrite, a before/after comparison (tokens, reduction %, characters, redundant sentences removed, contradictions, ambiguities, quality before/after), copy and download.
- **Testing**: synthetic test-input generation, a dry-run that runs the original and optimized prompt on the same input with the same model, temperature 0.0, wrapper, and output limit, rule-based response checks, and an in-memory performance/cost monitor (counts only, no prompt text).

Synthetic dry-run inputs can also be written from the terminal:

```powershell
python -m src.synthetic_inputs --count 12 --seed 42
```

Limits to know: quality scores come from a fixed rule rubric, dry-run checks are heuristics on generated responses, dry-run cost stays blank when the execution model has no record in `configs/model_pricing.json`, and semantic preservation is word overlap, not proof of equal meaning. Savings are estimates, not actual savings.

## Tests

```powershell
python -m pytest
```

Unit tests use fake tokenizers. They do not download an 8B model. One test uses the installed `tiktoken` package for an empty string, Unicode, and the encoding names of two OpenAI models. Hugging Face downloads are not part of the default test run.

## What the analyzer will and will not do

Measurable findings are things the code can point at: a repeated sentence, a repeated paragraph, a context block pasted twice between `---` lines, a repeated five-word phrase, or several blank lines in prose.

Subjective findings are review hints: a long prompt, a long sentence, filler such as "you are a helpful assistant", trailing spaces, or many labeled chat turns. A long prompt is not called inefficient just because it is long. Length gets an informational note that says length is not inefficiency.

Whitespace cleanup only collapses three or more blank lines in prose down to one blank line. It does not strip trailing spaces, because Markdown can use them as a hard line break. Fenced code, a document that looks like source code, JSON, and XML are left unchanged in the analyzer.

The **Enhance prompt** button on the Prompt Analyzer uses `token_enhancer_mvp/compressor.py`. It removes filler phrases such as "please note that" and "in order to", drops exact repeated lines, and protects fenced code, inline code, SQL, and JSON. It then recounts both prompts with the chosen model's tokenizer and checks that code, URLs, IDs, numbers, and constraint lines are still present. A failed check is shown as "review needed". Savings are labeled estimated, never actual. `FuturePromptOptimizer` in `src/optimizer_interface.py` stays a placeholder for that reason.

The optional LLM rewrite is used only when the box is ticked and a key is set in `.env`. Copy `.env.example` to `.env`, then add one key:

| Key | Provider | Default endpoint | Default model |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` | `gemini-3.5-flash-lite` |
| `OPENAI_API_KEY` (or `LLM_API_KEY`) | OpenAI or OpenAI-compatible | `https://api.openai.com/v1` | `gpt-4o-mini` |

If both keys are set, the OpenAI key is used. `LLM_MODEL` changes the model. `LLM_BASE_URL` changes the endpoint. Gemini uses Google's OpenAI-compatible API, so no extra package is needed. Restart the server after you edit `.env`. The rewrite is rejected when it drops code or is not shorter.

```powershell
Copy-Item .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_key_here
```

## Project layout

```text
app.py                          Streamlit entry point
webapp/                         FastAPI web page and JSON API
vscode-extension/               VS Code extension (Enhance and Analyze commands)
configs/model_pricing.json     Rate card
src/tokenizer_service.py       Token counting
src/cost_calculator.py         Decimal cost estimates
src/prompt_analyzer.py         Rule-based findings
src/prompt_decomposer.py       Section counts you asked for
src/model_comparison.py        Per-model counts and costs
src/dataset_generator.py       Synthetic prompts
src/batch_processor.py         CSV batches
src/optimizer_interface.py     Future rewriter contract (placeholder)
src/prompt_enhancer.py         Rule-based rewriter used by the analyzer
token_enhancer_mvp/            Compressor, eval script, FastAPI server and web UI
src/ui/                        Dashboard pages
tests/                         Pytest suite
data/synthetic/                Generated prompts (not committed)
data/results/                  Optional exports
artifacts/figures/             Saved chart HTML
```

## Known limitations

- Prices are a dated snapshot, not a live feed.
- Local counts are not provider-reported usage.
- Claude cannot be tokenized locally here.
- Gemini's local tokenizer is optional, experimental, and text-only. If it is missing or rejects a model id, the count is blank.
- OpenAI chat framing is only applied for cookbook snapshots and aliases listed in code.
- Thinking tokens, images, audio, and tool schemas are not invented. Add them to the token boxes only when you already have those counts.
- Cache storage fees and 1-hour Anthropic cache writes are documented in notes and are not a separate calculator field.
- The same-count table on the Cost Calculator page does not re-tokenize.
- Uploaded CSV text is included in the results export. Keep that file private if the prompts are not synthetic.
- The analyzer will miss paraphrases that are not almost identical, and it will not notice that two different sentences mean the same thing unless their characters overlap heavily.

## Roadmap

1. Import a provider usage object and store it as `provider_reported`, still separate from local estimates.
2. Optional Claude `count_tokens` and Gemini count calls that run only after you explicitly allow the prompt to be sent.
3. A rewriter that takes the original prompt and the measurable findings, produces a candidate, recounts both, subtracts the cost of the optimizer call, and checks that the original requirements are still present.
4. Report savings as actual only after that check. Until then the label stays estimated or unavailable.

`src/optimizer_interface.py` is the seam for step 3. `classify_savings` refuses to call a figure actual unless the optimized request was evaluated and the requirements were checked. A first rule-based rewriter now lives in `src/prompt_enhancer.py` and reports only estimated savings.

The standalone enhancer lives in `token_enhancer_mvp/`:

```powershell
\.\.venv\Scripts\python.exe -m token_enhancer_mvp.eval
\.\.venv\Scripts\python.exe -m token_enhancer_mvp.server
```

The server listens on `http://127.0.0.1:8000`. It needs `fastapi` and `uvicorn`, which are not in `requirements.txt`.
