// Live mode: the site built with VITE_LIR_API set. The variable is read when data.ts loads, so it is set first.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.hoisted(() => {
  vi.stubEnv("VITE_LIR_API", "http://127.0.0.1:8765/");
});

import { App } from "./App";
import { forgetPassages, LIVE_API, type PassageFile } from "./data";
import { dataFetch, readPassages, readSummary } from "./testdata";

const summary = readSummary();
const LIVE_TEXT = "A short text typed for the demo.";

/** What `lir serve` answers: a passage file with one passage, without the control that needs a second document. */
function liveAnswer(): PassageFile {
  const file = readPassages(summary.passages.math.file);
  return {
    ...file,
    class: "web",
    available: 1,
    conditions: file.conditions.filter((name) => name !== "otherdoc"),
    passages: [
      {
        ...file.passages[0],
        doc_id: "live",
        credit: { label: "Text sent to live mode", source: "Text sent to live mode", row: 0, licence: "not part of the corpus; nothing is stored" },
      },
    ],
  };
}

let calls: { url: string; init?: RequestInit }[] = [];
let answer: () => Response = () => new Response(JSON.stringify(liveAnswer()), { status: 200 });

beforeEach(() => {
  calls = [];
  answer = () => new Response(JSON.stringify(liveAnswer()), { status: 200 });
  forgetPassages();
  const files = dataFetch([]);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.startsWith("http")) {
      calls.push({ url, init });
      return answer();
    }
    return files(input);
  }));
  window.history.replaceState(null, "", "#/passage?class=math");
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function openForm() {
  const view = render(<App />);
  await waitFor(() => expect(view.container.querySelector("[data-token]")).not.toBeNull());
  return view;
}

describe("live mode", () => {
  it("is on only because the build was given a local server's address", () => {
    expect(LIVE_API).toBe("http://127.0.0.1:8765/");
  });

  it("posts the text to the local server and shows the passage it answers with", async () => {
    await openForm();
    const gallery = screen.getByTestId("credit").textContent;
    fireEvent.change(screen.getByLabelText(/Text to translate/), { target: { value: LIVE_TEXT } });
    fireEvent.click(screen.getByRole("button", { name: "Translate" }));
    await waitFor(() => expect(screen.getByTestId("credit").textContent).toContain("Text sent to live mode"));
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe(`http://127.0.0.1:8765/translate?class=${summary.classes[0].id}`);
    expect(calls[0].init?.method).toBe("POST");
    expect(calls[0].init?.body).toBe(LIVE_TEXT);
    expect(new Headers(calls[0].init?.headers).get("Content-Type")).toBe("text/plain; charset=utf-8");
    expect(screen.getByTestId("credit").textContent).toContain("nothing is stored");
    const controls = Array.from((screen.getByLabelText(/or a control/) as HTMLSelectElement).options).map((option) => option.value);
    expect(controls).not.toContain("otherdoc");

    fireEvent.click(screen.getByRole("button", { name: "Back to the gallery" }));
    expect(screen.getByTestId("credit").textContent).toBe(gallery);
  });

  it("passes on the server's reason when it refuses a text", async () => {
    answer = () => new Response(JSON.stringify({ error: "the text is too short to score: it needs at least two tokens" }), { status: 422 });
    await openForm();
    fireEvent.change(screen.getByLabelText(/Text to translate/), { target: { value: "a" } });
    fireEvent.click(screen.getByRole("button", { name: "Translate" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("too short to score");
    expect(screen.getByTestId("credit").textContent).not.toContain("live mode");
  });
});
