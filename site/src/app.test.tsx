import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { forgetPassages, num, rowsOf, tokensOf } from "./data";
import { nats, visible } from "./format";
import { dataFetch, readPassages, readSummary } from "./testdata";

const summary = readSummary();
let requests: string[] = [];

beforeEach(() => {
  requests = [];
  forgetPassages();
  vi.stubGlobal("fetch", vi.fn(dataFetch(requests)));
  window.localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "#/");
});

function open(hash: string) {
  window.history.replaceState(null, "", hash);
  return render(<App />);
}

describe("the ledger view", () => {
  it("shows each direction's verdict and one table row per class", async () => {
    const view = open("#/ledger");
    await screen.findByRole("heading", { name: /loss ledger/i });
    const ledger = rowsOf(summary.tables.ledger);
    for (const direction of summary.directions) {
      fireEvent.click(screen.getByRole("radio", { name: direction.label }));
      expect(view.container.querySelector(".verdict strong")?.textContent).toBe(direction.verdict);
      const totals = ledger.filter((row) => row.direction === direction.id && row.line === "excess_global");
      const rows = within(screen.getByRole("table")).getAllByRole("row").slice(1);
      expect(rows).toHaveLength(totals.length);
      totals.forEach((total, k) => {
        expect(rows[k].textContent).toContain(String(total.class));
        expect(rows[k].textContent).toContain(nats(num(total.nats), 3));
      });
      const bars = view.container.querySelectorAll(".bars-row");
      expect(bars).toHaveLength(totals.length);
      bars.forEach((bar, k) => {
        expect(bar.getAttribute("tabindex")).toBe("0");
        expect(bar.getAttribute("aria-label")).toContain(`${nats(num(totals[k].nats))} nats`);
      });
    }
  });

  it("says that dialogue text is machine-generated", async () => {
    open("#/ledger");
    await screen.findByRole("heading", { name: /loss ledger/i });
    expect(document.body.textContent).toContain("SODA dialogues are machine-generated.");
  });
});

describe("the passage view", () => {
  it("moves between tokens with the arrow keys and shows what the receiver predicts", async () => {
    const cls = "math";
    const file = readPassages(summary.passages[cls].file);
    const direction = summary.directions[0];
    const tokens = tokensOf(file, file.passages[0], direction.id);
    const view = open(`#/passage?class=${cls}`);
    await waitFor(() => expect(view.container.querySelector("[data-token]")).not.toBeNull());
    expect(screen.getByTestId("credit").textContent).toContain(file.passages[0].credit.label);

    const first = view.container.querySelector<HTMLElement>('[data-token="0"]')!;
    expect(first.getAttribute("tabindex")).toBe("0");
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowRight" });
    const second = view.container.querySelector<HTMLElement>('[data-token="1"]')!;
    expect(document.activeElement).toBe(second);
    expect(second.getAttribute("aria-pressed")).toBe("true");
    expect(second.getAttribute("tabindex")).toBe("0");
    expect(first.getAttribute("tabindex")).toBe("-1");

    const detail = screen.getByRole("complementary", { name: "The selected token" });
    expect(detail.querySelector(".token-chip")?.textContent).toBe(visible(tokens[1].text));
    const rows = within(detail).getAllByRole("row").slice(1);
    expect(rows.map((row) => row.querySelector("th")?.textContent)).toEqual(["native", "tokonly", "global", "pooled", "local", "flex"]);
    const columns = file.passages[0].directions[direction.id];
    expect(rows[2].textContent).toContain(nats(columns.kl.global[1]));
    expect(rows[2].getAttribute("aria-current")).toBe("true");

    fireEvent.keyDown(second, { key: "End" });
    expect(document.activeElement?.getAttribute("data-token")).toBe(String(tokens.length - 1));
  });

  it("steps through the maps and keeps the choice in the address", async () => {
    const view = open("#/passage?class=poetry");
    await waitFor(() => expect(view.container.querySelector("[data-token]")).not.toBeNull());
    const maps = within(screen.getByRole("radiogroup", { name: "Map" })).getAllByRole("radio");
    expect(maps.map((node) => node.textContent)).toEqual(summary.maps);
    fireEvent.click(maps[3]);
    expect(window.location.hash).toContain("c=flex");
    expect(view.container.querySelector("[data-token]")?.getAttribute("aria-label")).toContain("under flex");
    fireEvent.keyDown(maps[3], { key: "ArrowLeft" });
    expect(window.location.hash).toContain("c=local");

    fireEvent.click(screen.getByRole("button", { name: "Next passage" }));
    expect(window.location.hash).toContain("p=1");
    const file = readPassages(summary.passages.poetry.file);
    expect(screen.getByTestId("credit").textContent).toContain(file.passages[1].credit.title ?? file.passages[1].credit.label);
  });

  it("offers only classes whose text may be shown", async () => {
    open("#/passage");
    const select = (await screen.findByLabelText("Class")) as HTMLSelectElement;
    const offered = Array.from(select.options).map((option) => option.value);
    expect(offered).toEqual(summary.classes.filter((c) => c.gallery).map((c) => c.id));
    expect(offered).not.toContain("web");
    expect(offered).not.toContain("code");
  });

  it("has no live mode unless the build was given a local server's address", async () => {
    const view = open("#/passage");
    await waitFor(() => expect(view.container.querySelector("[data-token]")).not.toBeNull());
    expect(screen.queryByRole("heading", { name: "Live mode" })).toBeNull();
    expect(view.container.querySelector("textarea")).toBeNull();
  });
});

describe("the whole site", () => {
  it("asks only for its own data files", async () => {
    const view = open("#/ledger");
    await screen.findByRole("heading", { name: /loss ledger/i });
    for (const name of ["Passage", "Anatomy", "Method"]) {
      window.location.hash = screen.getByRole("link", { name }).getAttribute("href")!;
      window.dispatchEvent(new HashChangeEvent("hashchange"));
      await screen.findByRole("link", { name, current: "page" });
    }
    await screen.findByRole("heading", { name: "Method", level: 2 });
    window.location.hash = "#/passage";
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    await waitFor(() => expect(view.container.querySelector("[data-token]")).not.toBeNull());
    expect(requests).toHaveLength(2);
    // A path with no host: the page's own origin, whatever folder the build is served from.
    for (const url of requests) expect(url).toMatch(/^\.?\/data\/(summary\.json|passages\/[a-z_]+\.json)$/);
  });

  it("switches between the light and dark themes", async () => {
    open("#/method");
    await screen.findByRole("heading", { name: "Method", level: 2 });
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    fireEvent.click(screen.getByRole("button", { name: /dark theme/i }));
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(window.localStorage.getItem("lir-theme")).toBe("dark");
  });

  it("shows the anatomy by token class, context and pairing, each with a table", async () => {
    const view = open("#/anatomy");
    await screen.findByRole("heading", { name: "Where the loss falls" });
    expect(screen.getAllByRole("heading", { level: 3 }).map((node) => node.textContent)).toEqual(["By token class", "By context", "By pairing"]);
    expect(screen.getAllByRole("table")).toHaveLength(3);
    const anatomy = rowsOf(summary.tables.anatomy).filter(
      (row) => row.direction === summary.directions[0].id && row.measure === "excess" && row.condition === "global" && row.feature === "token_class",
    );
    const rows = within(screen.getAllByRole("table")[0]).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(anatomy.length);
    anatomy.forEach((row, k) => expect(rows[k].textContent).toContain(nats(num(row.value), 3)));
    expect(view.container.querySelectorAll(".bars-whisker").length).toBeGreaterThan(0);
  });

  it("links every source and names the failed check on the method page", async () => {
    open("#/method");
    await screen.findByRole("heading", { name: "Method", level: 2 });
    const failures = summary.directions.flatMap((direction) => direction.failures);
    for (const failure of failures) expect(document.body.textContent).toContain(failure);
    const links = screen.getAllByRole("link").filter((node) => node.getAttribute("href")?.startsWith("http"));
    expect(links.length).toBeGreaterThanOrEqual(13);
    for (const cls of summary.classes) expect(document.body.textContent).toContain(cls.licence ?? "not on record");
  });
});
