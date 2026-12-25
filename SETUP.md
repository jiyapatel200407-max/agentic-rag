# Your setup steps (about 20 minutes)

Everything is already built. These are the only steps that need you. Do them in order.

## Step 1: Install (5 min)
Needs **Python 3.11 or 3.12** and Git.

```bash
cd agentic-rag
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Step 2: Get a free Gemini API key (2 min)
1. Go to https://aistudio.google.com/apikey and click **Create API key**.
2. Copy `.env.example` to a new file named `.env`.
3. Paste the key into `.env` after `GOOGLE_API_KEY=`.

## Step 3: Run it on demo data (2 min)
```bash
python -m pytest -q                 # 5 offline tests should pass
streamlit run ui/streamlit_app.py   # opens the app in your browser
```
Click an example question, then open **How I got this answer** to see the plan, memory, tool calls, evidence and citation check.
The first run downloads a small embedding model (~80 MB) once.

> If you get a "model not found" error, open AI Studio, check which Flash model it lists, and put that name in `LLM_MODEL` in `.env`.
> If you get `429 RESOURCE_EXHAUSTED`, you hit the free-tier limit: wait a minute (the app already retries), or set `MAX_SUBQUESTIONS=3` in `.env`.

**At this point the project fully works.** Steps 4 to 6 make it "live" and production-looking.

## Step 4: Switch to live GitHub data (10 min)
1. Create a **new, empty public repo** on GitHub, e.g. `atlas-project`.
2. Create a token: GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate.
   Repository access: only `atlas-project`. Permissions: **Issues: Read and write**, Metadata: Read.
3. In `.env` set `GITHUB_TOKEN=...` and `GITHUB_REPO=your-username/atlas-project`.
4. Fill the repo with the demo project (about 3 minutes):
   ```bash
   python -m scripts.seed_github
   ```
5. In `.env` set `DATA_SOURCE=github` and restart the app.

Now go to github.com, add a comment on an issue (e.g. "Contract signed today" on #8), and ask the agent again: it picks up the change.

## Step 5: LangSmith tracing (3 min, optional but looks great)
Free account at https://smith.langchain.com → Settings → API Keys → create. In `.env`:
```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
```
Every run now shows as a full trace tree in LangSmith. Take screenshots for the README.

## Step 6: Run the evals and publish (15 min)
```bash
python -m evals.run_evals            # ~30-40 min on free tier (60 runs). Use --limit 10 to try first.
```
Copy the table from `evals/results/report.md` into the **Results** section of `README.md`.

Then push to your own GitHub repo (a different repo from `atlas-project`):
```bash
git init && git add . && git commit -m "Agentic RAG over live project data"
git branch -M main
git remote add origin https://github.com/your-username/agentic-rag.git
git push -u origin main
```
`.env` is in `.gitignore`, so your keys are NOT uploaded. CI runs the offline tests on every push.

## Step 7: Record a 2-minute demo video
Show: the example question → the trace tabs → "Compare with basic RAG" → telling it a priority → a new chat that remembers it → a live change on GitHub. Put the link in the README.
