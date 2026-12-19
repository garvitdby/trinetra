import { useEffect, useState } from "preact/hooks";
import { LiveTab } from "./live/LiveTab";

const TABS = ["live", "upload", "about"] as const;
type Tab = (typeof TABS)[number];
const NAMES: Record<Tab, string> = { live: "Live", upload: "Upload", about: "About" };

const fromHash = (): Tab => {
  const h = location.hash.slice(1) as Tab;
  return TABS.includes(h) ? h : "live";
};

export function App() {
  const [tab, setTab] = useState<Tab>(fromHash);
  useEffect(() => {
    const on = () => setTab(fromHash());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);

  return (
    <>
      <header class="top">
        <div class="brand">
          <span class="logo" aria-hidden="true">◉</span>
          <div>
            <h1>TriNetra</h1>
            <p>In-browser CCTV analytics · decision support only</p>
          </div>
        </div>
        <nav role="tablist" aria-label="Sections">
          {TABS.map((t) => (
            <a key={t} role="tab" href={`#${t}`} aria-selected={tab === t} class={tab === t ? "active" : ""}>
              {NAMES[t]}
            </a>
          ))}
        </nav>
      </header>
      <main>
        {/* Live stays mounted so the camera keeps running while you read the other tabs. */}
        <div hidden={tab !== "live"}>
          <LiveTab />
        </div>
        {tab === "upload" && <section class="page"><h2>Upload</h2><p>Coming soon: run the server-side models on one image.</p></section>}
        {tab === "about" && <section class="page"><h2>About</h2><p>Coming soon: metrics, limitations and privacy.</p></section>}
      </main>
    </>
  );
}
