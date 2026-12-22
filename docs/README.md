# F1 machine learning projects: docs

Start here when you come back to this repo. Each project has its own folder with the same five files:

| File | Read it when you want to know... |
| --- | --- |
| `README.md` | what the project is, where it stands, and the key numbers |
| `build-log.md` | how it was built from A to Z: research, decisions, dead ends and why |
| `how-it-works.md` | each step in plain English, with interview questions |
| `debugging.md` | what to check when something breaks or a number looks wrong |
| `extending.md` | ideas for next steps, and where each change goes |

## Projects

| Project | Folder | Status |
| --- | --- | --- |
| Tire wear and pit strategy | [tire-strategy](tire-strategy/README.md) | Done: app, tests, results |
| Teammates from telemetry (1D CNN) | [teammate-telemetry](teammate-telemetry/README.md) | Code done and tested on generated laps; real data not run yet |
| Live win probability (GRU) | [win-probability](win-probability/README.md) | Code done and tested on generated races; real data not run yet |

The original plan for all three is in [f1_ml_project_blueprints.md](../f1_ml_project_blueprints.md). Parts of it are out of date; see "Where we differ from the blueprint" below.

## Things every project shares

### The data source

- **The blueprint says to use FastF1. That no longer works for free.** In October 2026, Formula 1 put its timing data behind a login. [FastF1 3.9](https://docs.fastf1.dev/changelog/index.html) now needs a paid F1TV Access plan or higher.
- **We tested it.** Without a login, the 2019, 2023 and 2025 races all failed to load.
- **We use [TracingInsights](https://github.com/TracingInsights) instead.** It has one free GitHub repository per season (`TracingInsights/2018` to `TracingInsights/2026`) containing the same data FastF1 gives you:
  - lap times, tires, positions and weather;
  - telemetry for every lap;
  - no account needed.
- **It is a volunteer project and could disappear.** Each project therefore caches every downloaded file in its `data/raw/` folder, which git ignores.
- **Folder layout:** `{season}/{Event name}/{Session}/`. Each session folder contains:
  - `session_laptimes.json`: every driver's laps;
  - `session_info.json`: the circuit and scheduled lap count;
  - one folder per driver code (e.g. `NOR/`), holding `laptimes.json` and `{lap}_tel.json` files.
- **Rate limit:** the GitHub API allows 60 requests an hour without a login. We use it only to list a season's events, which is one request per season. Files come from `raw.githubusercontent.com`, which has no such limit.
- **[OpenF1](https://openf1.org/) is a backup.** It is free from 2023 onward, but its `intervals` endpoint timed out when we tried it.

### Tools

- **Python and packages:** each project has its own `pyproject.toml` and is run with [uv](https://docs.astral.sh/uv/) (`uv run ...`). There is no global install.
- **Git:** one repository at the top folder, with each project in a subfolder.
- **GPU:** an RTX 5070 Ti, which needs a CUDA 12.8 or newer build of PyTorch. The telemetry project pins the `cu130` build in its `pyproject.toml`.

### Working rules we kept

1. **Split by whole races or sessions, never by laps.** Laps next to each other look alike, so mixing them makes a model look better than it is.
2. **Choose settings only on training seasons.** Look at the test seasons once, at the end.
3. **Always compare with a simple baseline.**
4. **Write down negative results** instead of quietly tuning until they look good.

### Where we differ from the blueprint

- **Data:** TracingInsights instead of FastF1 (see above).
- **Repository:** one repo with a subfolder per project, instead of a single `src/` package.
- **Tire project:** we check results against the next season rather than random folds, filter traffic by gap, and reject curved wear curves. Reasons are in its build log.
- **Telemetry project:** qualifying is one session in the data (no separate Q1, Q2 and Q3), so the test set is all qualifying sessions.
