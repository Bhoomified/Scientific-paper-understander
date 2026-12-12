import { describe, expect, it, vi } from "vitest";
import { layoutSteps } from "@/components/MethodFlow";
import { claim, paper } from "@/test/fixtures";
import { parseSse } from "./api";
import { toJson, toMarkdown } from "./export";
import { parseRoute } from "./router";
import { DEFAULT_CHOICES, isChoices, isProfile, load, OUR_COURSE, save } from "./storage";
import type { LevelResult } from "./types";

const summary: LevelResult = {
  level: "summary",
  summary: { tldr: claim({ text: "A verified TLDR.", cites: ["P1"] }), key_points: [claim()], audience: "Students.",
    key_numbers: [{ value: "68.4", claim: claim({ text: "Recall@10 improves to 68.4.", cites: ["P3"] }) }] },
  deep: null, visual: null, withheld: [claim({ status: "withheld", text: "Unsupported.", cites: [] })],
  trust: { verified: 3, rewritten: 0, withheld: 1, unverified: 0 }, meta: {},
};

describe("parseSse", () => {
  it("splits complete events and keeps the remainder", () => {
    const { events, rest } = parseSse('event: stage\ndata: {"stage":"parse","status":"done","detail":""}\n\nevent: result\ndata: {"le');
    expect(events).toEqual([{ event: "stage", data: { stage: "parse", status: "done", detail: "" } }]);
    expect(rest).toBe('event: result\ndata: {"le');
  });
});

describe("export", () => {
  it("writes markdown with statuses, citations, teaching-aid labels and the cited paragraphs", () => {
    const md = toMarkdown(paper, { summary });
    expect(md).toContain("# TraceNet");
    expect(md).toContain("**TLDR.** A verified TLDR. [P1] _(verified)_");
    expect(md).toContain("- **68.4**: Recall@10 improves to 68.4. [P3] _(verified)_");
    expect(md).toContain("**Who should read this** (teaching aid): Students.");
    expect(md).toContain("## Could not verify\n- Unsupported.");
    expect(md).toContain("**P3** (Results, page 2)\n> Recall@10 improves from 61.2 to 68.4.");
  });

  it("writes JSON with only the cited paragraphs", () => {
    const out = JSON.parse(toJson(paper, { summary }));
    expect(out.paper.title).toBe("TraceNet");
    expect(out.cited_paragraphs.map((p: { id: string }) => p.id)).toEqual(["P1", "P2", "P3"]);
    expect(out.levels.summary.trust.withheld).toBe(1);
  });
});

describe("storage", () => {
  it("falls back when localStorage throws or holds junk", () => {
    const spy = vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => { throw new Error("denied"); });
    expect(load("k", OUR_COURSE, isProfile)).toBe(OUR_COURSE);
    spy.mockRestore();
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("quota"); });
    expect(() => save("k", 1)).not.toThrow();
    set.mockRestore();
    window.localStorage.setItem("junk", "{not json");
    expect(load("junk", DEFAULT_CHOICES, isChoices)).toBe(DEFAULT_CHOICES);
    save("ok", { ...OUR_COURSE, level: "researcher" });
    expect(load("ok", OUR_COURSE, isProfile).level).toBe("researcher");
  });
});

describe("routing and layout", () => {
  it("parses the routes", () => {
    expect(parseRoute("/")).toEqual({ name: "home" });
    expect(parseRoute("/paper/abc123")).toEqual({ name: "paper", id: "abc123" });
    expect(parseRoute("/evaluation")).toEqual({ name: "evaluation" });
    expect(parseRoute("/paper/../x")).toEqual({ name: "home" });
    expect(parseRoute("/review/m1")).toEqual({ name: "review", model: "m1" });
    expect(parseRoute("/review/m9")).toEqual({ name: "home" });
  });

  it("lays method steps out in layers following next links", () => {
    const step = (id: string, next: string[]) => ({ id, label: id, detail: claim(), next });
    const pos = layoutSteps([step("a", ["b", "c"]), step("b", ["d"]), step("c", ["d"]), step("d", [])]);
    expect(pos.a.y).toBe(0);
    expect(pos.b.y).toBe(110);
    expect(pos.c.y).toBe(110);
    expect(pos.d.y).toBe(220);
    expect(pos.b.x).not.toBe(pos.c.x);
  });
});
