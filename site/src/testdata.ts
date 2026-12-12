// Test helpers: read the exported data from disk, as the built site reads it over HTTP.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { PassageFile, Summary } from "./data";

// Tests run from the site folder (`npm test`), where vite.config.ts is.
const DATA = resolve(process.cwd(), "public", "data");

export function readData(path: string): string {
  return readFileSync(resolve(DATA, path), "utf8");
}

export function readSummary(): Summary {
  return JSON.parse(readData("summary.json")) as Summary;
}

export function readPassages(file: string): PassageFile {
  return JSON.parse(readData(file)) as PassageFile;
}

/** A stand-in for fetch that serves the exported files and records every address asked for. */
export function dataFetch(requests: string[]) {
  return async (input: RequestInfo | URL): Promise<Response> => {
    const url = String(input);
    requests.push(url);
    const match = /^\.?\/data\/(.+)$/.exec(url);
    if (!match) return new Response("not found", { status: 404 });
    return new Response(readData(match[1]), { status: 200, headers: { "Content-Type": "application/json" } });
  };
}
