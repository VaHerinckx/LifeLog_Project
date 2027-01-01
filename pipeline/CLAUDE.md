# Python Processing — CLAUDE.md

Standards for the `pipeline/` directory.

## File Structure

- One file per data source, in its themed directory (`sources_processing/`, `topic_processing/`)
- Each file owns the full workflow: download → process → upload
- Multi-source coordination: separate file merges sources (e.g. `books_processing.py`)
- Utils: cross-source functions only (no source-specific logic in utils)

## Control Panel and Orchestration

- `run_lifelog.command` starts the control panel (`src/app/server.py`, http://127.0.0.1:8765); `run_lifelog.command --cli` or `python src/process_exports.py` is the terminal version
- Both use `src/orchestration/`:
  - `registry.py`: every source and topic, described once. **A new source or topic must be added here**
  - `planner.py`: order of the steps. Location is always rebuilt before the sources that need timezone correction
  - `importer.py`: how each export is recognised in Downloads and swapped in
  - `runner.py`: runs the steps; a failure only stops what depends on it
- The orchestration calls `create_*` and `upload_*` directly, not `full_*_pipeline()`. These functions must return `True`/`False`
- Jobs started from the panel have no keyboard: never add `input()` to a `create_*` function. Raise `NeedsInput` (`src/utils/interaction.py`) and offer a form in `src/app/fixit.py`
- `src/app/phone.py`: "Phone app" tab (signature end date, connected iPhone, free space); the install itself is `mobile/scripts/reinstall.command`
- Music: the Spotify export is the full history, ListenBrainz (API) adds what came after it. Sources are used in the order of `SOURCE_FILES` in `music_processing.py`, each one only after the end of the previous one. Last.fm still fills Aug 2023 - Jul 2026 and can be deleted once a newer Spotify export is in; keep `files/work_files/music_work_files/` (metadata cache)
- `'occasional': True` in the registry: source left out of a topic's "Update", only refreshed on request
- Tests: `python -m pytest tests`. `LIFELOG_DRY_RUN=1` runs everything except the uploads; `LIFELOG_DOWNLOADS` replaces the Downloads folder

## Standard Pipeline (Every Processor Must Implement)

Three menu options:
1. Download new data, process, and upload to Drive
2. Process existing data and upload to Drive
3. Upload existing processed files to Drive

**Reference implementation:** `src/sources_processing/moneymgr/moneymgr_processing.py`

**Function naming convention:**
- `download_[source]_data()` — Download
- `create_[source]_file()` — Process
- `upload_[source]_results()` — Upload
- `full_[source]_pipeline()` — Complete workflow

See [../docs/python-examples.md](../docs/python-examples.md) for complete code templates.

## Data Output Non-Negotiables

| Rule | Value |
|------|-------|
| Delimiter | Pipe `\|` |
| Encoding | **UTF-8** (UTF-16 breaks website parsing) |
| Output path | `files/processed_files/[category]/[source]_processed.csv` |
| Column style | snake_case |
| Date column | Always named `date` (never `Period`, `timestamp`) |
| Boolean columns | `is_*` or `has_*` prefix |
| Column order | identifiers → descriptive → numerical → dates → booleans |

## Code Organization Rules

- **Imports:** Always at top of file — never inside functions
- **Timezone:** Use `time_difference_correction()` from `src.utils.utils_functions` for UTC/GMT timestamps
- **Tracking:** Call `record_successful_run('category_source', 'active')` on success
  - Tracking file: `files/tracking/last_successful_runs.csv`
- **Status messages:** 🚀 Starting, ✅ Completed, ❌ Failed, ⚠️ Warning

## References

- Code templates: [../docs/python-examples.md](../docs/python-examples.md)
- Integration testing: [../docs/data-integration.md](../docs/data-integration.md)
- Compliance checklist (200+ items): [../docs/python_processing_compliance_checklist.txt](../docs/python_processing_compliance_checklist.txt)
