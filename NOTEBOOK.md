# CiteWise notebook services

The [public notebook](https://citewise-lpu.vercel.app) uses two separate FastAPI projects on the existing Vercel Hobby team. They have independent cold starts, a single inference slot per instance and limited CPU and bandwidth. No paid generation API is configured. The services are public and unauthenticated. Add server-side abuse controls, quota monitoring and privacy review before inviting a large cohort.

## Retrieval

`POST https://citewise-lpu-inference.vercel.app/api/notebook/retrieve` takes a query, a library flag and up to twelve candidate strings. It returns candidate indices with similarity scores and, only when requested, up to five library passages. Scores are ranking signals. They do not measure exam probability or factual correctness. The frontend keeps source names and full uploaded documents in the browser. Avoid sending sensitive text.

MiniLM embeds questions and passages. A keyword boost and relevance threshold reduce unrelated library hits. A previously trained SmolLM2 adapter is used to break close ties between indexed lesson topics. The uploaded documents never enter a gradient update. The shared index is limited to selected material and the existing lessons. See [training and evaluation](LPU_TUTOR.md) and [inference packaging](inference/README.md).

### Updating the shared index

Keep source data under the ignored backend/private directory. Only index material you can offer to students. Remove identifiers, private URLs and confidential assessment content before indexing. The automatic filters are limited. Inspect both file labels and emitted passages manually before publishing.

The manifest is a UTF-8 JSON list. Each entry has a display name and a local file path to a UTF-8 JSON array of page strings. Run from the repository root in the training environment with sentence-transformers, PyTorch and NumPy installed. Optional additional.json beside the manifest contains reviewed objects with name, page and text fields.

```powershell
backend/.venv/Scripts/python inference/export.py backend/private/lpu26/adapter backend/private/cloud
backend/.venv/Scripts/python inference/library.py backend/private/lpu26/manifest.json backend/private/cloud/assets
Set-Location backend/private/cloud
vercel link --project citewise-lpu-inference
vercel deploy --prod
```

Export requires the private adapter artifacts or a new training run. Review the generated passages.json before the deployment step. Source material, model binaries and account credentials are excluded from Git.

## Generation

`POST https://citewise-notebook-llm.vercel.app/generate` takes a task, prompt, list of source strings, optional prior question and count. Grounded tasks include answer, summary, cards, flow and map. Only the explicitly selected general task accepts an empty source list. Qwen3-0.6B Q4_0 runs via llama.cpp. A pinned [quantized model](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF) is downloaded to temporary storage on cold start and verified against SHA-256. The model may be slow or inaccurate, especially with technical material. Source excerpts, cloze practice and timed tests work without generation.

### Build and deploy

From a Linux x86-64 shell with Python 3.12, curl and tar, run the following from the backend root. On Windows use WSL for the first command. The script creates an isolated temporary compiler environment and builds AVX2 shared libraries for the function. It does not require Docker. The Vercel project needs Python 3.12. Set the frontend origin in generator/app.py if deploying elsewhere.

```sh
bash generator/runtime.sh
python generator/build.py
cd backend/private/generation
vercel link --project citewise-notebook-llm
vercel deploy --prod
```

### Check a deployed instance

```python
import requests
q = "What causes water to evaporate?"
passage = "Water evaporates when sunlight warms the ocean surface."
retrieved = requests.post("https://citewise-lpu-inference.vercel.app/api/notebook/retrieve",
    json={"query": q, "candidates": ["Plants need nitrogen.", passage], "library": False}, timeout=30)
assert retrieved.json()["ranked"][0]["index"] == 1 and not retrieved.json()["library"]
response = requests.post("https://citewise-notebook-llm.vercel.app/generate",
    json={"task":"answer", "prompt":q, "sources":[passage]}, timeout=120)
response.raise_for_status()
print(response.json()["answer"])
```

The API does not log prompts in application code or write student text to a database. Hosting infrastructure handles network requests. Browser storage is local to the profile. The original Supabase routes are separate from these deployments.
