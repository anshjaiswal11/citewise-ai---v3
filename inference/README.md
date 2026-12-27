# CiteWise CPU inference service

[Student site](https://citewise-lpu.vercel.app) · [Service health](https://citewise-lpu-inference.vercel.app/health)

The Vercel function runs the trained course selector on CPU. MiniLM retrieves candidate topics, then the merged SmolLM2 adapter chooses between close results from the same course. Unrelated or weak matches can return no result. The service cannot generate arbitrary long-form answers. The reflection endpoint compares a student's explanation with individual lesson sentences. Similarity does not imply correctness, particularly for negations and numerical claims.

## Build from the private checkpoint

From the backend repository root, use the Python environment described in [LPU_TUTOR.md](../LPU_TUTOR.md). The build requires the training environment and a local adapter folder containing adapter weights, adapter configuration, run metadata and the matching lesson index. A checkout without those private files can use the hosted service or train its own adapter.

```powershell
backend/.venv/Scripts/python inference/export.py backend/private/lpu26/adapter backend/private/cloud
Set-Location backend/private/cloud
vercel link --project citewise-lpu-inference
vercel deploy --prod
```

Use a dedicated clean output folder. The exporter merges LoRA updates into the pinned base checkpoint, quantises weight matrices with a signed 8-bit scale per row, and retains the three output token vectors in floating point. Runtime dependencies are in `requirements.txt`. NumPy implements the two forward passes. For narrowly scoped input lengths this allows a single function to load the two models without PyTorch. Cold starts can take longer than warm requests.

The packaged data includes the two model tokenizers, model arrays, lesson centroids, authored lesson cards and exam catalogue. It excludes raw documents, training examples, student account data, local environment files and private upload routes. The app neither persists study text nor includes it in URLs. All inference endpoints are public. The service processes one inference request at a time per instance and returns 503 if busy. The Hobby deployment is usage-limited. Monitor quotas and configure abuse controls before a large rollout.

## Endpoints

- `GET /api/exams/lessons` returns the lesson list and capability flags.
- `GET /api/exams/catalogue` returns the separate historical exam catalogue.
- `POST /api/exams/match` accepts a query and an optional course code. Omit the course for global search.
- `POST /api/exams/reflect` accepts course, zero-based lesson index and explanation. Do not send sensitive identifying information.

The hosted model matched 56/57 course-scoped development prompts. MiniLM routed 50 directly and the adapter was consulted for seven. The confidentiality probe was routed to integrity. This exercise used one prompt per lesson and three choices per course. It cannot estimate future exam accuracy or general conversational ability. The same development set informed method selection.

Model sources are [Hugging Face SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The code exports the locally trained adaptation and a quantised representation for service use. Weights are excluded from this repository.
