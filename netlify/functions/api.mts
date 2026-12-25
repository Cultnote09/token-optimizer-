import { execFile, spawn } from "node:child_process";
import { mkdtemp } from "node:fs/promises";
import { createInterface } from "node:readline";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

let backend: Promise<string> | undefined;
let unpacked: Promise<string> | undefined;

async function unpack() {
  const directory = await mkdtemp(join(tmpdir(), "token-optimizer-"));
  await promisify(execFile)("tar", [
    "-xzf", join(process.cwd(), "netlify/python-runtime.tar.gz"),
    "-C", directory,
  ]);
  return directory;
}

async function startBackend() {
  unpacked ??= unpack().catch((error) => {
    unpacked = undefined;
    throw error;
  });
  const directory = await unpacked;
  const child = spawn(join(directory, "python/bin/python3.12"), ["start-python.py"], {
    cwd: join(directory, "app"),
    env: {
      ...process.env,
      PYTHONPATH: join(directory, "packages"),
      PYTHONDONTWRITEBYTECODE: "1",
      XDG_CACHE_HOME: tmpdir(),
      TIKTOKEN_CACHE_DIR: join(tmpdir(), "token-optimizer-tiktoken"),
    },
    stdio: ["ignore", "pipe", "ignore"],
  });

  return new Promise<string>((resolve, reject) => {
    const lines = createInterface({ input: child.stdout });
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error("FastAPI startup timed out"));
    }, 15_000);
    child.once("error", reject);
    child.once("close", () => {
      clearTimeout(timer);
      backend = undefined;
      reject(new Error("FastAPI exited"));
    });
    lines.once("line", (line) => {
      const port = Number(line);
      if (!Number.isInteger(port) || port < 1 || port > 65535) {
        child.kill();
        reject(new Error("FastAPI returned an invalid port"));
        return;
      }
      clearTimeout(timer);
      child.unref();
      lines.close();
      child.stdout.destroy();
      resolve(`http://127.0.0.1:${port}`);
    });
  });
}

export default async function handler(request: Request) {
  try {
    backend ??= startBackend().catch((error) => {
      backend = undefined;
      throw error;
    });
    const origin = await backend;
    const url = new URL(request.url);
    const headers = new Headers();
    for (const name of ["content-type", "accept"]) {
      const value = request.headers.get(name);
      if (value) headers.set(name, value);
    }
    return await fetch(`${origin}${url.pathname}${url.search}`, {
      method: request.method,
      headers,
      body: ["GET", "HEAD"].includes(request.method) ? undefined : await request.arrayBuffer(),
      redirect: "manual",
      signal: AbortSignal.timeout(45_000),
    });
  } catch {
    return Response.json({ detail: "The token optimizer API is temporarily unavailable." }, { status: 503 });
  }
}

export const config = { path: "/api/*" };
