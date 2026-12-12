// The explorer's data contract. `lir export-site` writes these files; see src/lir/export_site.py.

export type Cell = string | number | boolean | null;
export type Row = Record<string, Cell>;

export interface Table {
  columns: string[];
  rows: Cell[][];
}

export interface DirectionInfo {
  id: string;
  source: "A" | "B";
  receiver: "A" | "B";
  label: string;
  verdict: string;
  one_key_classes: string[];
  keyring_classes: string[];
  docs: number;
  tokens: number;
  exact_rate: number | null;
  vocab: number | null;
  failures: string[];
}

export interface ClassInfo {
  id: string;
  gallery: boolean;
  source: string | null;
  source_label: string | null;
  licence: string | null;
  note: string;
}

export interface Summary {
  schema: number;
  run: { id: string; config_hash: string; seed: number };
  models: Record<"A" | "B", { hf: string; name: string; layer: number }>;
  directions: DirectionInfo[];
  classes: ClassInfo[];
  conditions: string[];
  maps: string[];
  ledger_lines: string[];
  token_classes: string[];
  rule: {
    text: string | null;
    commit: string | null;
    date: string | null;
    one_key_share: number;
    one_key_classes: number;
    keyring_share: number;
    keyring_classes: number;
  };
  limits: { control_recovery: number; recovery_min_gap: number };
  passages: Record<string, { file: string; passages: number; available: number; bytes: number }>;
  tables: Record<"classes" | "ledger" | "anatomy" | "pairing", Table>;
}

export interface Credit {
  label: string;
  source: string;
  row: number;
  licence: string;
  title?: string;
  url?: string;
  note?: string;
}

export interface DirectionColumns {
  pos: number[];
  start: number[];
  end: number[];
  token_class: number[];
  freq_bin: number[];
  exact: number[];
  word_start: number[];
  target: number[];
  loss: Record<string, number[]>;
  kl: Record<string, number[]>;
  top: Record<string, number[]>;
}

export interface Passage {
  doc_id: string;
  text: string;
  credit: Credit;
  directions: Record<string, DirectionColumns>;
}

export interface PassageFile {
  schema: number;
  class: string;
  conditions: string[];
  token_classes: string[];
  available: number;
  strings: string[];
  passages: Passage[];
}

export interface Prediction {
  text: string;
  percent: number;
}

/** One evaluated token of the receiver. Its scores describe the prediction made after reading it. */
export interface Token {
  index: number;
  pos: number;
  start: number;
  end: number;
  text: string;
  tokenClass: string;
  freqBin: number;
  exact: boolean;
  wordStart: boolean;
  target: string;
}

/** A stretch of the passage: a token, or text that no score belongs to. */
export interface Segment {
  text: string;
  token: number | null;
}

export const TOP_K = 3;

/** A table's rows as objects keyed by column name. */
export function rowsOf(table: Table): Row[] {
  return table.rows.map((cells) => Object.fromEntries(table.columns.map((name, k) => [name, cells[k] ?? null])));
}

export function num(value: Cell | undefined): number {
  return typeof value === "number" ? value : Number.NaN;
}

export function tokensOf(file: PassageFile, passage: Passage, direction: string): Token[] {
  const columns = passage.directions[direction];
  if (!columns) return [];
  return columns.pos.map((pos, index) => ({
    index,
    pos,
    start: columns.start[index],
    end: columns.end[index],
    text: passage.text.slice(columns.start[index], columns.end[index]),
    tokenClass: file.token_classes[columns.token_class[index]] ?? "other",
    freqBin: columns.freq_bin[index],
    exact: columns.exact[index] === 1,
    wordStart: columns.word_start[index] === 1,
    target: file.strings[columns.target[index]] ?? "",
  }));
}

export function predictionsOf(file: PassageFile, columns: DirectionColumns, condition: string, index: number): Prediction[] {
  const flat = columns.top[condition];
  if (!flat) return [];
  const out: Prediction[] = [];
  for (let k = 0; k < TOP_K; k += 1) {
    const at = (index * TOP_K + k) * 2;
    if (at + 1 >= flat.length) break;
    out.push({ text: file.strings[flat[at]] ?? "", percent: flat[at + 1] });
  }
  return out;
}

/**
 * The passage as stretches of text in reading order. Text before the first evaluated token, after the last
 * one or between two of them belongs to no token. Two tokens can share characters, where a tokenizer splits
 * inside one: the later token then shows only what the earlier one left, which may be nothing.
 */
export function segmentsOf(text: string, tokens: Token[]): Segment[] {
  const out: Segment[] = [];
  let cursor = 0;
  for (const token of tokens) {
    if (token.start > cursor) out.push({ text: text.slice(cursor, token.start), token: null });
    out.push({ text: text.slice(Math.max(cursor, token.start), token.end), token: token.index });
    cursor = Math.max(cursor, token.end);
  }
  if (cursor < text.length) out.push({ text: text.slice(cursor), token: null });
  return out;
}

function dataUrl(path: string): string {
  return `${import.meta.env.BASE_URL}data/${path}`;
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  return (await response.json()) as T;
}

export function loadSummary(): Promise<Summary> {
  return getJson<Summary>(dataUrl("summary.json"));
}

const passageCache = new Map<string, Promise<PassageFile>>();

export function loadPassages(file: string): Promise<PassageFile> {
  let pending = passageCache.get(file);
  if (!pending) {
    pending = getJson<PassageFile>(dataUrl(file));
    pending.catch(() => passageCache.delete(file));
    passageCache.set(file, pending);
  }
  return pending;
}

/** Drop the passage files kept in memory, so that the next read asks for them again. */
export function forgetPassages(): void {
  passageCache.clear();
}

/** Live mode: the address of a local `lir serve`, or nothing. Never set in a deployed build. */
export const LIVE_API: string | undefined = import.meta.env.VITE_LIR_API || undefined;

/**
 * One text scored by a local `lir serve`, in every direction. `cls` picks whose `local` and `flex` maps are used.
 * The answer is a passage file with one passage. The server's own reason is passed on when it refuses.
 */
export async function translateLive(api: string, text: string, cls: string): Promise<PassageFile> {
  const url = `${api.replace(/\/$/, "")}/translate?class=${encodeURIComponent(cls)}`;
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "text/plain; charset=utf-8" }, body: text });
  if (!response.ok) {
    const reason = await response.json().then((body: { error?: string }) => body.error, () => undefined);
    throw new Error(reason ?? `the server answered ${response.status}`);
  }
  return (await response.json()) as PassageFile;
}
