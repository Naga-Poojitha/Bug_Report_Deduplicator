Bug Report Deduplicator & Prioritizer (AI-42)
A Streamlit application that accepts bug-report CSV files, finds likely duplicate pairs with Python title similarity, verifies candidates using the Groq API, assigns AI severity to unique bugs, and creates developer-ready summaries.
Features
CSV upload and validation for the six required columns.
CSV preview with Streamlit.
Candidate duplicate generation using `difflib.SequenceMatcher`, grouped by module.
Groq verification returning JSON decisions and reasons.
Python safeguards before and after AI: reports from different modules are never grouped as duplicates.
AI severity and justification alongside the original reporter severity.
Developer-ready summaries and cleaned CSV download.
Pandas handles counts, grouping, sorting, and tabular data; the LLM does not calculate application totals.
Dataset
`data/bug_reports.csv` is a synthetic demonstration dataset with 100 rows. It contains no real personal or confidential data. Replace it only with data you are authorised to use.
Required columns:
`bug_id`, `module`, `reported_on`, `title`, `steps`, `reporter_severity`.
Setup (Windows PowerShell)
Open this folder in VS Code.
Create and activate a virtual environment:
```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
Install dependencies:
```powershell
   python -m pip install -r requirements.txt
   ```
Add your key to `.streamlit/secrets.toml`:
```toml
   GROQ_API_KEY = "your_actual_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
Keep `secrets.toml` private. It is ignored by Git.
Run:
```powershell
   streamlit run app.py
   ```
Groq model
The default is `openai/gpt-oss-120b`. You can change the model ID in the sidebar or set `GROQ_MODEL` in Streamlit secrets. Check the current Groq model catalogue before changing it: https://console.groq.com/docs/models.
AI workflow
Python validates the uploaded CSV.
Python compares title similarity only within the same module and limits the candidate list.
Groq receives only candidate pairs and the fields needed to assess them.
Python checks the module rule again before creating duplicate groups.
One representative is retained from each confirmed group. Original data is not modified.
Groq assigns severity and creates a developer summary for each retained report.
Pandas sorts the unique bugs and prepares the downloadable CSV.
Prompts
All prompts are stored in `prompts/`:
`duplicate_detection.txt`
`severity_assignment.txt`
`bug_summary.txt`
Testing
See `test-log.md`. Run the test cases and record actual PASS/FAIL outcomes. Do not mark tests as passed until you have executed them.
Responsible AI
Reporter severity is preserved next to AI severity.
AI output is a recommendation and must be manually reviewed.
Different modules are never considered duplicates.
Do not upload personal, confidential, or unauthorised production bug data.
Manually verify at least 10 duplicate decisions before submission.
Deployment
Deploy on Streamlit Community Cloud. Add `GROQ_API_KEY` (and optionally `GROQ_MODEL`) under the app's Secrets settings. Never commit the real key.
Assignment
T.I.M.E. Generative AI Mini-Project 42 — Bug Report Deduplicator & Prioritizer.