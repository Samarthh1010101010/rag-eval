import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, ApiError, type Me } from "./api";
import { Ask, type Entry } from "./Ask";
import { SourcePanel, type Selection } from "./Cited";
import { Review } from "./Review";

function SignIn({ onEnter }: { onEnter: (me: Me) => void }) {
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function enter(go: () => Promise<Me>) {
    setBusy(true);
    setError("");
    try { onEnter(await go()); } catch (e) { setError((e as Error).message); setBusy(false); }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); void enter(() => api.login(name, password)); };
  return (
    <main className="signin">
      <h1>Ask the literature. <br />Then <mark>check the source.</mark></h1>
      <p className="lead">Every answer cites the abstracts it came from. If they do not answer your question, it says so.</p>
      <button disabled={busy} onClick={() => void enter(api.guest)}>Continue as guest</button>
      <form onSubmit={submit}>
        <h2>Have an account?</h2>
        <label htmlFor="name">Name</label>
        <input id="name" autoComplete="username" required value={name} onChange={(e) => setName(e.target.value)} />
        <label htmlFor="password">Password</label>
        <input id="password" type="password" autoComplete="current-password" required value={password}
          onChange={(e) => setPassword(e.target.value)} />
        <button className="quiet" disabled={busy}>Sign in</button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}
    </main>
  );
}

export function App() {
  const [me, setMe] = useState<Me | null | undefined>(undefined); // undefined: not checked yet
  const [failed, setFailed] = useState("");
  const [view, setView] = useState<"ask" | "review">("ask");
  const [entries, setEntries] = useState<Entry[]>([]);
  const [selected, setSelected] = useState<Selection | null>(null);
  const close = useCallback(() => setSelected(null), []);

  useEffect(() => {
    api.me().then(setMe, (e: ApiError) => { setMe(null); if (e.status !== 401) setFailed(e.message); });
  }, []);

  if (me === undefined) return null;
  if (!me) return <>{failed && <p className="error" role="alert">{failed}</p>}<SignIn onEnter={(m) => { setFailed(""); setMe(m); }} /></>;

  async function signOut() {
    try { await api.logout(); } catch (e) { setFailed((e as Error).message); return; }
    setEntries([]); setSelected(null); setView("ask"); setMe(null);
  }
  const go = (v: "ask" | "review") => { setView(v); setSelected(null); };
  return (
    <>
      <header>
        <strong>Cited literature assistant</strong>
        {me.role === "reviewer" && (
          <nav aria-label="Main">
            <button className="link" aria-current={view === "ask" ? "page" : undefined} onClick={() => go("ask")}>Ask</button>
            <button className="link" aria-current={view === "review" ? "page" : undefined} onClick={() => go("review")}>Review</button>
          </nav>
        )}
        <span className="who">{me.role === "guest" ? "Guest" : me.name}</span>
        <button className="link" onClick={() => void signOut()}>Sign out</button>
      </header>
      {failed && <p className="error" role="alert">{failed}</p>}
      <div className={selected ? "desk open" : "desk"}>
        {view === "ask"
          ? <Ask entries={entries} setEntries={setEntries} selected={selected} onSelect={setSelected} />
          : <Review selected={selected} onSelect={setSelected} />}
        {selected && <SourcePanel selection={selected} onClose={close} />}
      </div>
    </>
  );
}
