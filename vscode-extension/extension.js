"use strict";

const vscode = require("vscode");
const http = require("http");
const https = require("https");

let output = null;

function getOutput() {
  if (!output) {
    output = vscode.window.createOutputChannel("Token Analyzer");
  }
  return output;
}

function setting(key, fallback) {
  return vscode.workspace.getConfiguration("tokenAnalyzer").get(key, fallback);
}

function postJson(path, payload) {
  const base = setting("tokenAnalyzer.serverUrl", "http://127.0.0.1:8000").replace(/\/+$/, "");
  const url = new URL(base + path);
  const body = JSON.stringify(payload);
  const transport = url.protocol === "https:" ? https : http;

  return new Promise((resolve, reject) => {
    const req = transport.request(
      {
        hostname: url.hostname,
        port: url.port || (url.protocol === "https:" ? 443 : 80),
        path: url.pathname + url.search,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(body),
        },
        timeout: 60000,
      },
      (res) => {
        let raw = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => (raw += chunk));
        res.on("end", () => {
          let data = null;
          try {
            data = JSON.parse(raw);
          } catch (err) {
            data = null;
          }
          if (res.statusCode >= 200 && res.statusCode < 300 && data) {
            resolve(data);
            return;
          }
          const detail = data && data.detail ? data.detail : `Request failed (${res.statusCode})`;
          reject(new Error(typeof detail === "string" ? detail : JSON.stringify(detail)));
        });
      }
    );
    req.on("timeout", () => {
      req.destroy(new Error("The server took too long to answer."));
    });
    req.on("error", (err) => {
      reject(
        new Error(
          `${err.message}. Is the server running? Start it with: python -m webapp.server`
        )
      );
    });
    req.write(body);
    req.end();
  });
}

function selectedText() {
  const editor = vscode.window.activeTextEditor;
  if (!editor) {
    vscode.window.showWarningMessage("Open a file and select prompt text first.");
    return null;
  }
  const selection = editor.selection;
  const text = editor.document.getText(selection);
  if (!text.trim()) {
    vscode.window.showWarningMessage("Select prompt text first.");
    return null;
  }
  return { editor, selection, text };
}

async function enhanceSelection() {
  const picked = selectedText();
  if (!picked) return;
  const { editor, selection, text } = picked;

  try {
    const result = await postJson("/api/enhance", {
      prompt: text,
      model_id: setting("tokenAnalyzer.modelId", "gpt-4o-mini"),
      use_llm: setting("tokenAnalyzer.useLlm", true),
    });

    const enhanced = result.optimized_prompt;
    if (!enhanced || enhanced === text) {
      vscode.window.showInformationMessage(result.message || "No change found for this text.");
      return;
    }

    const before = result.original_input_tokens;
    const after = result.optimized_input_tokens;
    const saved =
      before !== null && before !== undefined && after !== null && after !== undefined
        ? before - after
        : null;
    const summary =
      saved === null
        ? "Replace selection with the enhanced prompt?"
        : `Replace selection? ${before} to ${after} tokens (estimated ${saved} saved).`;

    const replace = "Replace selection";
    const preview = "Show preview";
    const choice = await vscode.window.showInformationMessage(summary, replace, preview);
    if (choice === replace) {
      await editor.edit((builder) => builder.replace(selection, enhanced));
      vscode.window.showInformationMessage(`Selection enhanced. ${result.message}`);
    } else if (choice === preview) {
      const doc = await vscode.workspace.openTextDocument({ content: enhanced, language: "markdown" });
      await vscode.window.showTextDocument(doc, vscode.ViewColumn.Beside, true);
    }
  } catch (err) {
    vscode.window.showErrorMessage(`Token Analyzer: ${err.message || err}`);
  }
}

async function analyzeSelection() {
  const picked = selectedText();
  if (!picked) return;
  const { text } = picked;
  const channel = getOutput();

  try {
    const result = await postJson("/api/analyze", {
      prompt: text,
      model_id: setting("tokenAnalyzer.modelId", "gpt-4o-mini"),
      output_tokens: 0,
    });
    channel.clear();
    channel.appendLine(result.report || JSON.stringify(result, null, 2));
    channel.show(true);

    const tokens = result.counted && result.counted.success ? result.counted.token_count : null;
    const cost =
      result.estimate && result.estimate.per_request_cost !== undefined
        ? ` Estimated request cost: ${result.estimate.per_request_cost} ${result.estimate.currency}.`
        : "";
    const tokenText = tokens === null ? "Token count unavailable." : `${tokens} input tokens.`;
    vscode.window.showInformationMessage(`${tokenText}${cost} See the Token Analyzer output panel.`);
  } catch (err) {
    vscode.window.showErrorMessage(`Token Analyzer: ${err.message || err}`);
  }
}

function activate(context) {
  context.subscriptions.push(
    vscode.commands.registerCommand("tokenAnalyzer.enhanceSelection", enhanceSelection),
    vscode.commands.registerCommand("tokenAnalyzer.analyzeSelection", analyzeSelection)
  );
}

function deactivate() {
  if (output) output.dispose();
  output = null;
}

module.exports = { activate, deactivate };
