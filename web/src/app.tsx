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
