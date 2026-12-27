# CiteWise Exam Trends

Students open `/exam-trends`, choose their university and course, and practise questions tied to past topics. The new catalogue is public. The only fields it serves are course metadata, session labels, topic tags, study prompts, source links, page numbers, weights and evaluation results. Existing student uploads stay separate.

## What the starter run covers

| Course | Sources | Student experience |
| --- | --- | --- |
| Lovely Professional University CSE205 | One [community scan](https://github.com/sauravhathi/lpu-cse/blob/37a0183af3741d9755eb06f4367eff232e26206b/Subjects/CSE205%20-%20DATA%20STRUCTURES%20AND%20ALGORITHMS/CSE205%20End%20Term%20Question%20Paper.pdf) | 10 topics, practice only |
| Lovely Professional University INT306 | One [community scan](https://github.com/sauravhathi/lpu-cse/blob/37a0183af3741d9755eb06f4367eff232e26206b/Subjects/INT306%20-%20DATABASE%20MANAGEMENT%20SYSTEMS/INT306%20Database%20Management%20System%20Question%20Paper.pdf) | 5 topics, practice only |
| IGNOU MCS-021 | Six [term-end papers](backend/exams/starter/papers.csv) from June 2020 to June 2023, with gaps | 14 topics, ranking and one historical check |

The LPU scans have no confirmed sitting dates. Their attribution comes from the community archive. The tags are a manual sample of topics with one supporting page per sitting. Absence of a tag can mean it was missed. Never infer exam dates from file creation dates. Check the current syllabus before relying on historical coverage.

The starter question bank contains 37 original exercises, including shared topics across courses. The language model saw 53 course-and-question combinations. The original papers are not bundled and their text was not used as a language-model target.

## Run locally on Windows

The two Git checkouts are siblings. From the shared workspace, run the following in PowerShell. Python 3.12 and Node 22 were used locally.

```powershell
Set-Location backend/backend
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install fastapi uvicorn httpx PyMuPDF
.venv/Scripts/python -m uvicorn exams.standalone:app --host 127.0.0.1 --port 8000
```

If you already have the working environment, skip creation and installation. In a second terminal from the workspace run the following.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

Open [the exam page](http://localhost:3000/exam-trends). The standalone service only serves the catalogue. The existing dashboard and sign-in need your regular Supabase settings and the full API. The full API already includes this route. Use one backend on port 8000 at a time.

## Add an LPU archive

Use past exams you have permission to process. Exclude unreleased material, answer scripts with student details and credentials. For sensitive papers use a non-synced directory outside OneDrive. The included `private/` folder is excluded from Git and Docker builds, but your OS may sync it.

1. From the backend repo's inner `backend/` folder, copy `exams/starter` to a new working directory such as `private/lpu`. Keep or remove starter rows as needed. Add each subject's topic vocabulary to `keywords.csv` and original reviewed exercises to `questions.csv`. Use a unique ID per concept. The same ID shares its question bank across universities. Use a course prefix to keep exercises separate.
2. For PDFs, create `private/lpu/manifest.csv` with a header and one row per sitting. The example filenames and months below are placeholders. Paths resolve relative to the manifest. Use consistent spelling and separate exam types, course codes and syllabus versions. Merge alternate sets for the same sitting after review.

```csv
university,course,exam,session,path
Lovely Professional University,CSE205,End term,2023-12,2023-12.pdf
Lovely Professional University,CSE205,End term,2024-12,2024-12.pdf
Lovely Professional University,CSE205,End term,2025-12,2025-12.pdf
```

3. Suggest topic tags locally. This uses keyword matching. Image-only scans require OCR or manual tagging first. Verify suggested tags against each paper, including any missed synonyms and misleading matches. Do not treat answer options as independent topic evidence.

```powershell
.venv/Scripts/python -m exams.import_pdf private/lpu/manifest.csv private/lpu/keywords.csv private/lpu/review.csv
```

4. Add the reviewed rows to `private/lpu/papers.csv` under its existing header. You can also enter them manually. Each tag uses `topic_id:page_number` with one-based pages. Use `private` for the source to omit the link. A public HTTPS link is visible to everyone. The session is `YYYY-MM` or `undated`. Keep only one undated reference per course and exam.
5. Build and inspect a candidate. The command below expects every topic to have at least one question. Keep the raw PDFs and draft questions outside the exported catalogue.

```powershell
.venv/Scripts/python -m exams.train private/lpu private/candidate.json
.venv/Scripts/python -m unittest -v exams.test_exams
```

After reviewing all public fields, run `.venv/Scripts/python -m exams.train private/lpu exams/catalogue.json`. The running API reads the regenerated file on request. Browser caches may last one minute. For a container deployment, rebuild the image.

## How rankings are trained and tested

Each university, course and exam type has a separate history. Three dated sittings enable ranking as a product rule. This is a small sample. Prefer substantially more papers from the same syllabus. With fewer than three, the app displays topics alphabetically.

For each candidate decay factor (1, 0.85, 0.6), one occurrence earns a weight of decay raised to the number of later sittings. A topic gets one vote per sitting. Expanding-window validation starts with two earlier papers and chooses the factor with the most top-three topic hits. Ties favour ordinary frequency. Equal topic scores break by topic ID. Undated papers never influence rankings.

With four or more dated sittings, the newest is set aside before choosing weights for the displayed test. The comparison baseline counts topics equally. After the check, all dated papers are used to fit the live ranking. On the [June 2023 IGNOU paper](https://webservices.ignou.ac.in/Pre-Question/Question%20Paper%20June%202023/SOCIS/BCA/MCS-021.pdf), both approaches matched three of three broad topics. This single retrospective check cannot establish prediction accuracy. Tagging was done with access to the archive. For a prospective test, freeze the topic vocabulary and rankings before collecting the next paper, then have someone independently tag it. Record topic hits and coverage across multiple exams. Do not claim exact question probabilities.

## Fine-tune your own question writer

The optional training job adapts SmolLM2-135M-Instruct with LoRA on the attention query and value projections. It conditions on university, course, exam and topic, and computes loss only on the exercise and end token. Training can run on CPU. The first run downloads the pinned base weights. For separate training and production hosts, keep the adapter with its base revision and run metadata on the training host.

```powershell
.venv/Scripts/python -m pip install -r exams/requirements-train.txt
.venv/Scripts/python -m exams.model exams/catalogue.json private/adapter-v2 --epochs 2
.venv/Scripts/python -m exams.model exams/catalogue.json private/adapter-v2 --drafts private/drafts-v2.csv
```

Use new paths for every run. The local starter run saved `private/adapter/adapter_model.safetensors` and `private/adapter/run.json`. Its two training losses were 3.0858 and 2.5526. These are optimisation diagnostics only. Some drafts were off-topic or assumed missing figures. The app serves reviewed questions only. Check solvability, relevance, duplicates, marks and formatting before adding any draft to `questions.csv` and rebuilding. For quality evaluation, set aside independent prompts and use faculty review before expanding access. The offline workflow keeps model inference costs out of student requests.

## Deploy

- **Existing CiteWise deployment** — from the inner backend folder install `requirements.txt`, retain your existing Supabase and Groq environment, set `FRONTEND_URL` to the frontend origin, then start `python -m uvicorn main:app --host 0.0.0.0 --port 8000`. Use the host's assigned port where required. Verify `GET /api/exams/catalogue` returns JSON. No database migration is needed.
- **Standalone API** — build from the inner backend directory with `docker build -f Dockerfile.exams -t citewise-exams .`. Run `docker run --rm -p 8000:8000 -e FRONTEND_URL=https://your-frontend.example citewise-exams`. On a managed container service set the same frontend origin and expose the configured port over HTTPS. This image contains only the public catalogue and API code.
- **Next.js** — deploy the frontend repo with its normal build command `npm run build`. Set `NEXT_PUBLIC_API_URL` to the API origin without `/api`, plus your actual `NEXT_PUBLIC_SUPABASE_URL` and `NEXT_PUBLIC_SUPABASE_ANON_KEY` at build time. Keep service role keys and Groq credentials on the backend. For the full app point the frontend at the full backend. A standalone API alone cannot serve the existing document and study tools.
- **Smoke test** — open `/exam-trends` on the deployed frontend, check that both university selectors load, then verify a paper link and the held-out result. Check CORS origins if the browser fails while direct requests succeed.
