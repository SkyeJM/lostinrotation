import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { tokensOf } from "./data";
import { nats } from "./format";
import { readPassages, readSummary } from "./testdata";
import { PassageBody } from "./views/PassageView";

afterEach(cleanup);

const summary = readSummary();
const galleryClasses = summary.classes.filter((c) => c.gallery).map((c) => c.id);

describe("the exported gallery", () => {
  it("has a passage file for every gallery class and for no other", () => {
    expect(Object.keys(summary.passages).sort()).toEqual([...galleryClasses].sort());
    expect(galleryClasses.length).toBeGreaterThan(0);
  });

  describe.each(galleryClasses)("%s", (cls) => {
    const file = readPassages(summary.passages[cls].file);

    it("shows the source credit of every passage in every direction", () => {
      expect(file.passages).toHaveLength(summary.passages[cls].passages);
      for (const passage of file.passages) {
        for (const direction of summary.directions) {
          const view = render(<PassageBody file={file} passage={passage} direction={direction} condition="global" />);
          const credit = screen.getByTestId("credit");
          expect(credit.textContent).toContain(passage.credit.label);
          expect(credit.textContent).toContain(`Licence: ${passage.credit.licence}`);
          if (passage.credit.title) expect(credit.textContent).toContain(passage.credit.title);
          if (passage.credit.url) expect(credit.querySelector("a")?.getAttribute("href")).toBe(passage.credit.url);
          if (passage.credit.note) expect(credit.textContent).toContain(passage.credit.note);
          view.unmount();
        }
      }
    });

    it("gives every token its value in words, not only in colour", () => {
      const passage = file.passages[0];
      for (const direction of summary.directions) {
        const tokens = tokensOf(file, passage, direction.id);
        const kl = passage.directions[direction.id].kl.global;
        const view = render(<PassageBody file={file} passage={passage} direction={direction} condition="global" />);
        const shown = view.container.querySelectorAll("[data-token]");
        // A token whose characters all belong to the token before it has no text of its own to show.
        expect(shown.length).toBeGreaterThan(0);
        expect(shown.length).toBeLessThanOrEqual(tokens.length);
        shown.forEach((node) => {
          const index = Number(node.getAttribute("data-token"));
          expect(node.getAttribute("aria-label")).toContain(`KL ${nats(kl[index])} nats under global`);
        });
        expect(view.container.querySelector(".passage")?.textContent?.replace(/[↵·]/g, "")).toBe(passage.text.replace(/[↵·]/g, ""));
        view.unmount();
      }
    });
  });
});
