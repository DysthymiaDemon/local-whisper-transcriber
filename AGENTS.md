# AGENTS.md

## Instructions

- Always start and keep caveman mode on.
- If caveman mode was off at the start of a new chat, report that status.
- For blocked model downloads, see [offline setup and CPU model sources](docs/offline_setup.md#cpu-model-sources).
- When the user asks for `git add commit push`, stage relevant repo changes, commit with an appropriate summary and description, and push the current branch without asking again.
- If normal `git push` cannot prompt for credentials, use the PAT stored in Windows Credential Manager target `GitHub - https://api.github.com/DysthymiaDemon` via an in-memory `http.extraHeader` push. Do not print, commit, or persist the token.
- This shell may block PowerShell `Add-Type`; use Python `ctypes` to read that Credential Manager target, extract the PAT in memory, then run `git -c http.https://github.com/.extraHeader="AUTHORIZATION: basic <base64(x-access-token:PAT)>" push origin <branch>`.
