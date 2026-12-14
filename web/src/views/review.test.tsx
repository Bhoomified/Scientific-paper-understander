import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SectionNav } from "@/components/review/ReviewLayout";
import { MetricCard } from "@/components/review/primitives";
import { TooltipProvider } from "@/components/ui/tooltip";
import { m1Review } from "@/test/m1Fixture";
import { m1Blocks, totalParams } from "./review/ArchitectureFlow";
import { meanCurve } from "./review/charts";
import { ConfusionMatrix } from "./review/ConfusionMatrix";
import { LiveDemo } from "./review/LiveDemo";
import { PublishedTable } from "./review/sections";
import { M1_NAV, ReviewM1 } from "./ReviewM1";

const respond = (status: number, body: unknown) => Promise.resolve(new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }));

afterEach(() => vi.unstubAllGlobals());

describe("section navigator", () => {
  it("lists the seven sections in order, marks the active one and jumps on click", async () => {
    const onJump = vi.fn();
    render(<SectionNav items={M1_NAV} active="dataset" onJump={onJump} />);
    const links = within(screen.getByRole("navigation", { name: "Sections" })).getAllByRole("link");
    expect(links).toHaveLength(7);
    expect(links.map((l) => l.getAttribute("href"))).toEqual(["#problem", "#paper", "#dataset", "#model", "#training", "#sota", "#results"]);
    expect(links[2]).toHaveAttribute("aria-current", "true");
    expect(links[0]).not.toHaveAttribute("aria-current");
    await userEvent.click(links[5]);
    expect(onJump).toHaveBeenCalledWith("sota");
  });
});

describe("M1 review page", () => {
  it("renders all seven sections and charts from the API data", async () => {
    vi.stubGlobal("fetch", vi.fn((url: string) => (String(url).endsWith("/review/m1") ? respond(200, m1Review) : respond(404, { detail: "no" }))));
    render(<TooltipProvider><ReviewM1 /></TooltipProvider>);
    await screen.findByRole("heading", { name: "Results and analysis" });
    for (const id of M1_NAV.map((n) => n.id)) expect(document.getElementById(id)).not.toBeNull();
    expect(screen.getByTestId("metric-best")).toHaveTextContent("0.699 ± 0.010");
    const macro = within(screen.getByTestId("chart-macro_f1")).getByRole("img");
    expect(macro.getAttribute("aria-label")).toContain("Tiny M1 (with context BiLSTM) 0.699");
    expect(within(screen.getByTestId("chart-class-share")).getByRole("img").getAttribute("aria-label")).toContain("test: background 37.0%");
    expect(screen.getByTestId("planned-scibert")).toHaveTextContent("historical configuration");
    expect(screen.getByTestId("baselines-table")).not.toHaveTextContent(/state of the art|SOTA/i);
  });

  it("says when the review data cannot be loaded", async () => {
    vi.stubGlobal("fetch", vi.fn(() => respond(500, { detail: "boom" })));
    render(<TooltipProvider><ReviewM1 /></TooltipProvider>);
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the M1 review data");
  });

  it("shows Not available for a missing value instead of a number", () => {
    render(<MetricCard label="Params" value={null} />);
    expect(screen.getByText("Not available")).toBeInTheDocument();
  });
});

describe("confusion matrix", () => {
  it("toggles between counts and row-normalised shares, and between variants", async () => {
    render(<ConfusionMatrix confusion={m1Review.confusion} seed={0} />);
    expect(screen.getByTestId("cm-1-2")).toHaveTextContent("6");
    await userEvent.click(screen.getByRole("radio", { name: "Row-normalised" }));
    expect(screen.getByTestId("cm-1-2")).toHaveTextContent("30.0%");
    await userEvent.click(screen.getByRole("radio", { name: "Without context BiLSTM" }));
    expect(screen.getByTestId("cm-1-2")).toHaveTextContent("35.0%");
  });
});

describe("published comparison table", () => {
  it("labels a result on another dataset as not directly comparable and shows our micro-F1", () => {
    render(<PublishedTable rows={m1Review.published} ourMicro={0.7123} />);
    const rows = within(screen.getByTestId("published-table")).getAllByRole("row");
    const other = rows.find((r) => r.textContent?.includes("Other-dataset model"))!;
    const ours = rows.find((r) => r.textContent?.includes("Paper A"))!;
    expect(other).toHaveTextContent("not directly comparable");
    expect(ours).not.toHaveTextContent("not directly comparable");
    expect(screen.getByText("71.2")).toBeInTheDocument();
  });
});

describe("live demo", () => {
  it("shows 'Model not loaded' when the API answers 503 and never shows a prediction", async () => {
    vi.stubGlobal("fetch", vi.fn(() => respond(503, { detail: "Model not loaded: no M1 checkpoint" })));
    render(<LiveDemo examples={m1Review.examples} checkpointAvailable />);
    await userEvent.click(screen.getByRole("button", { name: /Label sentences/ }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Model not loaded: run make train-tiny");
    expect(screen.queryByRole("list", { name: "Predicted roles" })).toBeNull();
  });

  it("shows each sentence with its predicted role, confidence and the gold label", async () => {
    const probs = (top: string) => Object.fromEntries(["background", "objective", "method", "result", "other"].map((r) => [r, r === top ? 0.8 : 0.05]));
    vi.stubGlobal("fetch", vi.fn(() => respond(200, {
      labels: ["background", "method"], checkpoint: "checkpoints/m1_tiny", note: "live prediction of the trained M1 checkpoint",
      predictions: [{ sentence: "Deep nets are popular.", label: "background", probs: probs("background") }, { sentence: "We aim to make them smaller.", label: "method", probs: probs("method") }],
    })));
    render(<LiveDemo examples={m1Review.examples} checkpointAvailable />);
    await userEvent.click(screen.getByRole("button", { name: /Label sentences/ }));
    const list = await screen.findByRole("list", { name: "Predicted roles" });
    const items = within(list).getAllByRole("listitem");
    expect(items[0]).toHaveTextContent("80.0% confidence");
    expect(items[0]).toHaveTextContent("✓ matches gold label from dataset");
    expect(items[1]).toHaveTextContent("✗ differs from gold label from dataset (Objective)");
    await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/roles/predict", expect.objectContaining({ method: "POST" })));
  });
});

describe("architecture blocks", () => {
  it("adds up to the parameter counts reported for both variants", () => {
    expect(totalParams(m1Blocks(m1Review.config_tiny, 9188, true))).toBe(2495493);
    expect(totalParams(m1Blocks(m1Review.config_tiny, 9188, false))).toBe(1441541);
    expect(totalParams(m1Blocks(m1Review.config_tiny, null, true))).toBeNull();
  });

  it("averages loss curves only over the seeds that reached each epoch", () => {
    const curves = [
      { variant: "v", seed: 0, points: [{ epoch: 1, train_loss: 1, dev_loss: 2, dev_macro_f1: 0.1 }, { epoch: 2, train_loss: 0.5, dev_loss: 1, dev_macro_f1: 0.2 }] },
      { variant: "v", seed: 1, points: [{ epoch: 1, train_loss: 3, dev_loss: 2, dev_macro_f1: 0.1 }] },
    ];
    expect(meanCurve(curves, "train_loss")).toEqual([{ epoch: 1, value: 2, n: 2 }, { epoch: 2, value: 0.5, n: 1 }]);
  });
});
