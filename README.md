## Prompt Refinement Service

This package is a modular extraction of the **prompt refinement / prompt optimisation**
pipeline from the `dia` project. It provides:

- A Python API for running multi‑turn refinement conversations.
- A FastAPI service exposing `/start`, `/chat`, and `/finalize` endpoints.
- Evaluation hooks for scoring refinement quality.

The core orchestrator is `PromptRefiner`, which coordinates three agents:

- `AnalyzerAgent` – evaluates completeness and updates structured `ExtractedInfo`.
- `QuestionerAgent` – asks the next best clarifying question and proposes suggestions.
- `SynthesizerAgent` – turns the conversation into a final `RefinedPrompt`.

**Inputs and outputs**

- **Input**: a raw user prompt (string), typically high-level research or project goals.
- **Output**:
  - `RefinedPrompt` – optimized task description with summary and extracted dimensions.
  - `ExtractedInfo` – structured context (research question, methodology, evaluation, etc.)
    that is passed directly into the HM‑RAG decomposition service.

Downstream, the **HM‑RAG task decomposition** repo consumes the
`RefinedPrompt.refined` string and the `ExtractedInfo` instance to build a
multi‑phase research plan.

**Running the API**

```bash
uvicorn prompt_refinement.api.app:app --reload --port 8011
```

Evaluation logic and fixtures live in the `evaluation/` and `data/` folders
(to be populated with the same test cases used in `dia/prompt_handler`).

