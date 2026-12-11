import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { Choices } from "@/lib/types";
import { LevelSwitcher } from "@/views/Workspace";
import { claim, info, paper } from "@/test/fixtures";
import { ClaimItem } from "./ClaimItem";
import { PageHighlights } from "./PageHighlights";
import { PaperProvider, usePaper } from "./PaperContext";
import { ParagraphList } from "./ParagraphList";
import { sanitizeChoices, SettingsPanel } from "./SettingsPanel";
import { WithheldPanel } from "./WithheldPanel";

const wrap = (ui: React.ReactNode) => render(<TooltipProvider><PaperProvider paper={paper}>{ui}</PaperProvider></TooltipProvider>);

describe("LevelSwitcher", () => {
  it("shows three levels and marks LLM-only levels for the extractive baseline", async () => {
    const onChange = vi.fn();
    render(<TooltipProvider><LevelSwitcher level="summary" onChange={onChange} generator="extractive" /></TooltipProvider>);
    const group = screen.getByLabelText("Explanation level");
    const items = within(group).getAllByRole("radio");
    expect(items.map((i) => i.getAttribute("aria-label"))).toEqual(["Quick summary", "Deep explanation", "Visual"]);
    expect(items[0]).toHaveAttribute("aria-checked", "true");
    expect(within(items[1]).getByText("LLM")).toBeInTheDocument();
    expect(within(items[0]).queryByText("LLM")).toBeNull();
    await userEvent.click(items[1]);
    expect(onChange).toHaveBeenCalledWith("deep");
  });

  it("needs no LLM tag once an LLM generator is chosen", () => {
    render(<TooltipProvider><LevelSwitcher level="deep" onChange={() => {}} generator="ollama" /></TooltipProvider>);
    expect(screen.queryByText("LLM")).toBeNull();
  });
});

describe("claim badges", () => {
  it.each([
    ["supported", "Verified"], ["rewritten", "Rewritten"], ["withheld", "Could not verify"], ["unverified", "Not checked"],
  ] as const)("shows %s as '%s' with an icon and citation chips", (status, label) => {
    wrap(<ul><ClaimItem claim={claim({ status, cites: ["P1", "P2"] })} /></ul>);
    const badge = screen.getByText(label).closest("[data-status]");
    expect(badge).toHaveAttribute("data-status", status);
    expect(badge?.querySelector("svg")).not.toBeNull();
    expect(screen.getByRole("button", { name: "Show paragraph P1" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Show paragraph P2" })).toBeInTheDocument();
  });

  it("shows the verifier score on hover", async () => {
    wrap(<ul><ClaimItem claim={claim({ score: 0.91 })} /></ul>);
    await userEvent.hover(screen.getByText("Verified"));
    expect((await screen.findAllByText(/Verifier score 0\.91/)).length).toBeGreaterThan(0);
  });

  it("collects withheld claims in a collapsible panel", async () => {
    wrap(<WithheldPanel claims={[claim({ status: "withheld", text: "It flies to the moon.", original_text: "68.9 does not occur" })]} />);
    const toggle = screen.getByRole("button", { name: /Could not verify \(1\)/ });
    expect(screen.queryByText("It flies to the moon.")).toBeNull();
    await userEvent.click(toggle);
    expect(screen.getByText("It flies to the moon.")).toBeInTheDocument();
    expect(screen.getByText(/68\.9 does not occur/)).toBeInTheDocument();
  });
});

describe("citation click", () => {
  function ActiveHighlights({ page }: { page: number }) {
    const { active, byId } = usePaper();
    return <div data-testid={`page-${page}`}><PageHighlights paragraph={active ? byId[active] : null} page={page} /></div>;
  }

  it("highlights the cited paragraph in the text view and on its PDF pages", async () => {
    wrap(<><ul><ClaimItem claim={claim({ cites: ["P2"] })} /></ul><ParagraphList /><ActiveHighlights page={1} /><ActiveHighlights page={2} /></>);
    const article = document.getElementById("para-P2")!;
    expect(article).not.toHaveAttribute("data-active");
    expect(screen.queryAllByTestId("pdf-highlight")).toHaveLength(0);
    await userEvent.click(screen.getByRole("button", { name: "Show paragraph P2" }));
    expect(article).toHaveAttribute("data-active", "true");
    expect(screen.getByRole("button", { name: "Show paragraph P2" })).toHaveAttribute("aria-pressed", "true");
    const p1 = within(screen.getByTestId("page-1")).getAllByTestId("pdf-highlight");
    expect(p1).toHaveLength(1);
    expect(p1[0]).toHaveAttribute("data-paragraph", "P2");
    expect(p1[0].style.top).toBe("40%");
    expect(within(screen.getByTestId("page-2")).getAllByTestId("pdf-highlight")).toHaveLength(1);
  });

  it("clicking the claim text opens its first citation", async () => {
    wrap(<><ul><ClaimItem claim={claim({ cites: ["P1", "P2"] })} /></ul><ParagraphList /></>);
    await userEvent.click(screen.getByText("TraceNet encodes each paragraph with a bidirectional LSTM.", { selector: "button" }));
    expect(document.getElementById("para-P1")).toHaveAttribute("data-active", "true");
  });
});

describe("settings dropdowns", () => {
  const choices: Choices = { generator: "extractive", ollama_model: null, retriever: "bm25", role_prior: false, verifier: "m4" };

  it("greys out unavailable options and explains why", async () => {
    render(<TooltipProvider><SettingsPanel info={info} choices={choices} onChange={() => {}} /></TooltipProvider>);
    const trigger = screen.getByRole("combobox", { name: "Retriever" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    const m2 = await screen.findByRole("option", { name: /M2 dense retriever/ });
    expect(m2).toHaveAttribute("data-disabled");
    expect(m2).toHaveTextContent("Unavailable: checkpoint missing: run `make train-tiny`");
    expect(screen.getByRole("option", { name: /BM25/ })).not.toHaveAttribute("data-disabled");
  });

  it("disables the role-prior switch when M1 is missing", () => {
    render(<TooltipProvider><SettingsPanel info={info} choices={choices} onChange={() => {}} /></TooltipProvider>);
    expect(screen.getByRole("switch", { name: "Role prior" })).toBeDisabled();
    expect(screen.getByText("Unavailable: needs M1")).toBeInTheDocument();
  });

  it("calls onChange with the chosen verifier", async () => {
    const onChange = vi.fn();
    render(<TooltipProvider><SettingsPanel info={info} choices={choices} onChange={onChange} /></TooltipProvider>);
    const trigger = screen.getByRole("combobox", { name: "Verifier" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    await userEvent.click(await screen.findByRole("option", { name: /Lexical baseline/ }));
    expect(onChange).toHaveBeenCalledWith({ ...choices, verifier: "lexical" });
  });

  it("replaces stored choices the server cannot run", () => {
    const fixed = sanitizeChoices({ generator: "ollama", ollama_model: "x", retriever: "m2", role_prior: true, verifier: "m4" }, info);
    expect(fixed).toEqual({ generator: "extractive", ollama_model: null, retriever: "bm25", role_prior: false, verifier: "m4" });
  });
});
