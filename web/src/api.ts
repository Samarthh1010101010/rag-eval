export type Role = "guest" | "user" | "reviewer";
export interface Me { name: string; role: Role }
export interface Doc { doc_id: string; title: string; text: string }
export type Status = "answered" | "abstained" | "needs_review" | "review_approve" | "review_reject";
export interface Answer { status: Status; answer: string | null; citations: string[] }
export interface Asked extends Answer { request_id: string }
export interface Pending {
  request_id: string;
  data: { question: string; answer: string; citations: string[]; review_reasons: string[] };
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

async function call<T>(path: string, body?: unknown, method = body === undefined ? "GET" : "POST"): Promise<T> {
  let r: Response;
  try {
    r = await fetch(path, {
      method,
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("Could not reach the server. Check your connection and try again.", 0);
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const detail = typeof data.detail === "string" ? data.detail : `The request failed (${r.status}).`;
    throw new ApiError(detail.charAt(0).toUpperCase() + detail.slice(1), r.status);
  }
  return data as T;
}

const id = encodeURIComponent;
export const api = {
  me: () => call<Me>("/me"),
  guest: () => call<Me>("/guest", {}),
  login: (name: string, password: string) => call<Me>("/login", { name, password }),
  logout: () => call<unknown>("/logout", {}),
  ask: (question: string) => call<Asked>("/ask", { question }),
  answer: (request: string) => call<Answer>(`/answers/${id(request)}`),
  document: (doc: string) => call<Doc>(`/documents/${id(doc)}`),
  reviews: () => call<Pending[]>("/reviews"),
  decide: (request: string, decision: "approve" | "reject", note: string) =>
    call<unknown>(`/reviews/${id(request)}`, { decision, note }),
};
