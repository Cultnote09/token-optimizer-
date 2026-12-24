# Token Analyzer for VS Code

A small VS Code extension that sends the selected prompt text to the local
Token Analyzer server. It can enhance the selection or analyze it.

## Requirements

The local server must be running. From the project root:

```powershell
.\.venv\Scripts\python.exe -m webapp.server
```

The server listens on `http://127.0.0.1:8000`. The prompt stays on this machine unless the LLM rewrite runs. The extension calls the local server only. The server calls the LLM when `tokenAnalyzer.useLlm` is on and a key is in `.env`.

## Install for local use

Option A: copy the folder into the VS Code extensions folder.

```powershell
Copy-Item -Recurse -Force .\vscode-extension "$env:USERPROFILE\.vscode\extensions\local.token-analyzer-vscode-0.1.0"
```

Restart VS Code.

Option B: package it with the VS Code extension tool, then install the `.vsix` file.

```powershell
npx @vscode/vsce package
code --install-extension token-analyzer-vscode-0.1.0.vsix
```

## Use

1. Open a file with a prompt.
2. Select the prompt text.
3. Right-click and choose **Token Analyzer: Enhance Selection** or
   **Token Analyzer: Analyze Selection**.
4. For Enhance, pick **Replace selection** or **Show preview**. The preview
   opens in a new editor beside the current one. The editor does not change
   until you pick Replace.

You can also run both commands from the Command Palette.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `tokenAnalyzer.serverUrl` | `http://127.0.0.1:8000` | URL of the local server |
| `tokenAnalyzer.modelId` | `gpt-4o-mini` | Model used to count tokens |
| `tokenAnalyzer.useLlm` | `true` | Use the LLM rewrite when the server has a key |

Savings shown in the message are estimates. They are not actual savings.
Replace the selection only after you check the result.
