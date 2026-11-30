# Shared workspace and independent project

For work in the shared RL workspace, read `$HOME/Desktop/RL projects/AGENTS.md` and the current
root `pyproject.toml` and `uv.lock`. Do this even after this directory becomes
its own Git repository; parent instruction discovery may stop at that boundary.

Run from this directory with `"$HOME/Desktop/RL projects/bin/rl" python ...`,
`"$HOME/Desktop/RL projects/bin/rl" test ...`, and
`"$HOME/Desktop/RL projects/bin/rl" notebook`. Alternatively source
`"$HOME/Desktop/RL projects/activate.sh"` once and use `rl` directly.
The shared interpreter is `$HOME/Desktop/RL projects/.venv/bin/python`.
Do not create a child environment for routine local work or use system pip.

This project's minimal runtime requirements belong in its own `pyproject.toml`.
Coordinate root dependency changes, never run competing installers, and use
`rl add` followed by the workspace checks. Keep project boundaries intact.
For a real incompatibility, document a deliberate project-specific environment
exception instead of breaking other projects. Do not upgrade dependencies
during active experiments.

Use deterministic seeds where supported and record versions. Starter and
setup smoke tests are not evidence that an agent learned. Never fabricate
training results or benchmarks. Do not download models, access microphones,
call paid APIs, or provision cloud resources merely to verify development.

Before publication, test in a clean independent environment using only this
project's declared requirements and lockfile. Do not assume that imports which
work in the broad shared environment prove a complete dependency declaration.
Update local workspace references if the repository moves to another machine;
keep absolute machine paths out of package metadata and track no `.vscode`
settings. Read `README.md` for the independent build and test workflow.
