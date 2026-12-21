import { MEASURED_ON, TABLES } from "./metrics";

const REPO = "https://github.com/garvitdby/trinetra";

export function AboutTab() {
  return (
    <section class="page about">
      <h2>About TriNetra</h2>
      <p>
        TriNetra flags weapons, fire and smoke, and people tampering with an object you guard. It is a portfolio
        project and decision support only: it misses things and raises false alarms, so a person must check every
        alert. Don't rely on it for safety.
      </p>

      <h3>Privacy</h3>
      <ul>
        <li>
          Every model runs in your browser. Camera frames, uploaded photos, zones and snapshots stay on this device;
          nothing is sent to a server. After the first load it works offline.
        </li>
        <li>No face recognition, age or gender estimation in this demo. No analytics or cookies.</li>
      </ul>

      <h3>Measured metrics</h3>
      <p class="hint">
        Measured on {MEASURED_ON} with the deployed ONNX models. P = precision, R = recall. Full method in{" "}
        <a href={`${REPO}/blob/main/docs/metrics.md`}>docs/metrics.md</a>.
      </p>
      {TABLES.map((t) => (
        <figure key={t.title} class="metric">
          <figcaption>
            <strong>{t.title}</strong>
            <span class="hint">{t.note}</span>
          </figcaption>
          <div class="scroll">
            <table>
              <thead>
                <tr>{t.head.map((h) => <th key={h}>{h}</th>)}</tr>
              </thead>
              <tbody>
                {t.rows.map((r) => (
                  <tr key={r.join()}>{r.map((c, i) => <td key={i} class={i ? "mono" : ""}>{c.replace(/`/g, "")}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </figure>
      ))}

      <h3>In the browser</h3>
      <ul>
        <li>
          ONNX Runtime Web on the CPU (WebAssembly, 4 threads): about 200 ms per model per frame on the development
          laptop (Intel i7). On a phone: 112–117 ms for the person/object model and 102–107 ms each for weapon and
          fire/smoke. The person/object model runs every cycle; weapon and fire/smoke take turns.
        </li>
        <li>No WebGPU: its runtime file is larger than the 25 MiB the static host allows per file.</li>
        <li>
          Tracking is simpler than the Python CLI's ByteTrack: it predicts each box from its recent motion and
          matches all boxes at once by overlap. Ids can still swap when two people cross slowly or stop while overlapping.
        </li>
        <li>Zone-change mode (for objects too small to detect) is only in the Python CLI.</li>
      </ul>

      <h3>Known limitations</h3>
      <ul>
        <li>Weapon: 0.55 false alerts per minute in a kitchen clip (dark appliances, steel bottles and pots can read as guns). A weapon must show in 2 of the last 3 frames before it alerts.</li>
        <li>Knife recall is 0.069 on 29 test boxes, so knives are shown but never raise an alert.</li>
        <li>Fire/smoke: recall 0.437 on images from outside its training source; thin smoke is often missed.</li>
        <li>Guarded Object: while a person stands in front of the object, a removal is held back until the spot is visible again, then reported 3 s later. An object the detector stops seeing without anyone in front still counts as removed.</li>
        <li>The experimental accident classifier is not in this demo; it is only in the Python CLI and API.</li>
      </ul>

      <h3>Licences and credits</h3>
      <ul>
        <li>YOLO11 by Ultralytics (AGPL-3.0); the fine-tuned weights are AGPL-3.0 too. Source: <a href={REPO}>GitHub</a>.</li>
        <li>
          Models: <a href="https://huggingface.co/GarvItdby/trinetra-models">huggingface.co/GarvItdby/trinetra-models</a>.
        </li>
        <li>
          Weapon data:{" "}
          <a href="https://universe.roboflow.com/yolov7test-u13vc/weapon-detection-m7qso/dataset/16">
            Roboflow weapon-detection v16
          </a>{" "}
          (CC BY 4.0).
        </li>
        <li>
          Fire/smoke data: <a href="https://github.com/gaiasd/DFireDataset">D-Fire</a>, Venâncio et al., 2022 (CC0 1.0).
        </li>
      </ul>
    </section>
  );
}
