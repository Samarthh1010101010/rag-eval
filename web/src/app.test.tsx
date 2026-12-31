import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { closestSentence, parseAnswer } from "./evidence";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

/** Replies per "METHOD /path"; the last reply repeats. */
function server(routes: Record<string, [number, unknown][]>) {
  const calls: string[] = [];
  vi.stubGlobal("fetch", async (path: string, init: RequestInit) => {
    const key = `${init.method} ${path}`;
    calls.push(key);
    const replies = routes[key] ?? [[404, { detail: "not found" }]];
    const [status, body] = replies.length > 1 ? replies.shift()! : replies[0]!;
    return new Response(JSON.stringify(body), { status });
  });
  return calls;
}
const guest = { name: "guest-1", role: "guest" };

test("citations keep the claim they follow", () => {
  const parts = parseAnswer("Statins lower LDL [a, b]. Aspirin acts on platelets [c].", ["a", "b", "c"]);
  expect(parts.filter((p) => p.kind === "cite")).toEqual([
    { kind: "cite", id: "a", claim: "Statins lower LDL" },
    { kind: "cite", id: "b", claim: "Statins lower LDL" },
    { kind: "cite", id: "c", claim: "Aspirin acts on platelets" },
  ]);
});

test("an unknown citation stays visible as text", () => {
  expect(parseAnswer("Odd [999].", ["1"])).toEqual([{ kind: "text", text: "Odd [999]." }]);
});

test("closest sentence needs more than one shared word", () => {
  const text = "The trial had 40 patients. Statins reduce cholesterol in adults.";
  expect(closestSentence("Statins reduce cholesterol", text)).toBe(1);
  expect(closestSentence("Patients like football", text)).toBe(-1);
});

test("guest asks, opens the source and sees the matching sentence", async () => {
  server({
    "GET /me": [[401, { detail: "sign in" }]],
    "POST /guest": [[200, guest]],
    "POST /ask": [[200, { request_id: "r1", status: "answered", answer: "Statins reduce cholesterol [d1].", citations: ["d1"] }]],
    "GET /documents/d1": [[200, { doc_id: "d1", title: "Statin trial", text: "We ran a trial. Statins reduce cholesterol levels." }]],
  });
  render(<App />);
  await userEvent.click(await screen.findByText("Continue as guest"));
  expect(screen.queryByText("Review")).toBeNull();
  await userEvent.type(screen.getByLabelText("Question or claim to check"), "Do statins work?{Enter}");
  await userEvent.click(await screen.findByLabelText("Read source 1"));
  expect((await screen.findByText("Statins reduce cholesterol levels.")).tagName).toBe("MARK");
  await userEvent.keyboard("{Escape}");
  expect(screen.queryByText("Statin trial")).toBeNull();
});

test("a held answer appears after approval", async () => {
  server({
    "GET /me": [[200, guest]],
    "POST /ask": [[200, { request_id: "r1", status: "needs_review", answer: null, citations: [] }]],
    "GET /answers/r1": [[200, { status: "review_approve", answer: "Ask a doctor [d1].", citations: ["d1"] }]],
  });
  render(<App />);
  await userEvent.click(await screen.findByText("Should I stop taking aspirin?"));
  await userEvent.click(await screen.findByText("Check for a decision"));
  expect(await screen.findByText("Approved by a reviewer.")).toBeTruthy();
});

test("a refused question keeps the text and explains why", async () => {
  server({ "GET /me": [[200, guest]], "POST /ask": [[429, { detail: "question limit reached, try again later" }]] });
  render(<App />);
  const box = await screen.findByLabelText("Question or claim to check");
  await userEvent.type(box, "Do statins work?{Enter}");
  expect((await screen.findByRole("alert")).textContent).toBe("Question limit reached, try again later");
  expect((box as HTMLTextAreaElement).value).toBe("Do statins work?");
});

test("reviewer approves an answer", async () => {
  const item = { request_id: "r1", data: { question: "Dose?", answer: "Low [d1].", citations: ["d1"], review_reasons: ["dosing"] } };
  const calls = server({
    "GET /me": [[200, { name: "sam", role: "reviewer" }]],
    "GET /reviews": [[200, [item]], [200, []]],
    "POST /reviews/r1": [[200, { ok: true }]],
  });
  render(<App />);
  await userEvent.click(await screen.findByText("Review"));
  await userEvent.click(await screen.findByText("Approve"));
  expect(await screen.findByText(/Nothing is waiting/)).toBeTruthy();
  expect(calls).toContain("POST /reviews/r1");
});
