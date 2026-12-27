# LPU study tutor

[Live tutor](https://citewise-lpu.vercel.app) · [API health](https://citewise-lpu-inference.vercel.app/health)

The deployed release includes a free-standing study API and a student site on Vercel Hobby. Account and private document features are separate. The previous instructions below describe the full-precision local model. See [the inference build](inference/README.md) for the hosted release.

Open [the tutor](http://127.0.0.1:3000/lpu). The page is public on the local preview. Choose a course, enter a study question, and use **Find lesson**. Try the exercise before revealing its worked answer. Revision checkmarks are stored in that browser.

## Scope of this run

The tutor offers three selected topics for each of 19 courses. It routes a question to one of 57 written lessons. It cannot provide an arbitrary free-form answer. The lesson bank includes examples written for practice. The source labels identify the material used to select a topic. Sample exercises, lecture slides, scans and notes were excluded from exam-frequency calculations. Exam dates cannot be established from screenshot names or upload times.

The source inventory covers 28 accessible top-level Drive folders of 29 distinct links. A second CSE306 folder returned a 404. Two listings showed 50 entries and may be incomplete. This is a selection of course materials. Large files, archives, unsupported files, unreadable scans, duplicates and material outside the selected topics were not used comprehensively. Scholix, the YouTube playlist and the chat’s grading advice were excluded. Security courses cover defensive concepts. The app is independent of LPU.

The training script used 199 distinct text examples from 83 Drive file IDs. These are file IDs, not counts of independent papers. Short passages were matched to topics with subject-specific keywords, including OCR for photographed pages. OCR errors and imprecise matches are possible. The SmolLM2-135M-Instruct model has a rank-8 LoRA adapter on its query and value projections. The loss is over the three possible next-token choices. This is supervised lesson classification.

| Method | Correct matches on 57 development questions |
| --- | ---: |
| Base model | 21 |
| Adapter after one epoch | 19 |
| Adapter after two epochs | 23 |
| MiniLM similarity search | 56 |
| Similarity search with adapter for close calls | 56 |

MiniLM embeds the topic title, explanation, practice question, answer and selected source passages. A low similarity score can return no match. The hybrid model consults the adapter for a gap below 0.06 between the top two scores, which occurred seven times during development. There was no measured gain from tie-breaking on these questions. The 57 authored prompts were kept out of gradient training but used in method selection. They are closely related to the lesson bank and give no independent accuracy estimate. Collect new student questions, including unrelated queries and ambiguous wording, for independent testing.

## Restart on this PC

Run the following from the inner `backend/` folder of the backend checkout. The model and embedding weights are cached locally. The private directory is Git-ignored and may still sync through OneDrive. The original download cache is at `%LOCALAPPDATA%\CiteWise\study26`. The publication step exports only the lesson bank. The service does not save submitted study queries.

```powershell
$env:CITEWISE_TUTOR_DIR = "private/lpu26/adapter"
$env:HF_HUB_OFFLINE = "1"
.venv/Scripts/python -m uvicorn exams.standalone:app --host 127.0.0.1 --port 8000
```

From the frontend checkout, start the existing build with `npm.cmd run start -- --hostname 127.0.0.1 --port 3000`. The local preview used placeholder Supabase settings for unrelated account pages. For the full study app use real Supabase settings and run `main:app` in place of `exams.standalone:app`. The model path must be in the process environment.

## Repeat training

For a new Python 3.12 environment, install `exams/requirements-train.txt` along with FastAPI and Uvicorn. The first run on a new machine needs access to the pinned Hugging Face models. Leave offline mode unset until both are cached.

```powershell
.venv/Scripts/python -m exams.tutor_model private/lpu26/examples.json private/lpu26/adapter-v2 --epochs 2
.venv/Scripts/python -m exams.lesson_index private/lpu26/examples.json private/lpu26/adapter-v2
```

Check `run.json`, `evaluation.json`, and fresh test questions before switching the environment variable and restarting the service. The training input and raw data are private to this workspace. To add a course, add corresponding topics in the same order to the lesson bank and examples. The current decoder expects exactly three topics. In the training JSON each course has a course code and a topics array. Each topic contains a name in `topic`, a test question in `probe`, and an `examples` array of objects containing `text` and a source file `id`. Remove identifying data and check each label. Do not reorder the private inventory, since the local source-selection scripts use row positions.

## Hosting

The existing FastAPI app includes the lesson routes. Install the training dependencies on the inference host, mount the selected adapter directory privately with its index and evaluation files, and set `CITEWISE_TUTOR_DIR` before starting the API. Use a single model process initially. Configure access controls and rate limits before exposing model inference publicly. Keep student submissions, source excerpts, and raw Drive files outside the public web root. No model credentials belong in the frontend.

The lightweight `Dockerfile.exams` serves the public lesson cards and exam catalogue without the optional model dependencies. When the directory variable is unset, manual lesson selection still works and the search box is hidden.
