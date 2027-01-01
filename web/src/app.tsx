import { useEffect, useState } from "preact/hooks";
import { AboutTab } from "./about/AboutTab";
import { LiveTab } from "./live/LiveTab";
import { UploadTab } from "./upload/UploadTab";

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
    // A file dropped outside the drop box would otherwise replace the app (and stop the camera).
    const block = (e: DragEvent) => e.preventDefault();
    addEventListener("dragover", block);
    addEventListener("drop", block);
    return () => {
      removeEventListener("hashchange", on);
      removeEventListener("dragover", block);
      removeEventListener("drop", block);
    };
  }, []);

  return (
    <>
      <header class="top">
        <div class="brand">
          <svg class="logo" viewBox="0 0 32 32" aria-hidden="true">
            <path class="eye" d="M16 3Q28 16 16 29Q4 16 16 3ZM13.25 16a2.75 2.75 0 1 0 5.5 0a2.75 2.75 0 1 0-5.5 0Z" />
            <path class="arcs" d="M6.5 9Q.5 16 6.5 23M25.5 9Q31.5 16 25.5 23" />
          </svg>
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
        {/* Live and Upload stay mounted: the camera keeps running and the chosen photo stays. */}
        <div hidden={tab !== "live"}>
          <LiveTab />
        </div>
        <div hidden={tab !== "upload"}>
          <UploadTab active={tab === "upload"} />
        </div>
        {tab === "about" && <AboutTab />}
      </main>
    </>
  );
}
