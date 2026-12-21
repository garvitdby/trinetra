// Rows copied cell for cell from docs/metrics.md (backticks included);
// test/metrics.test.ts fails if a row isn't in that file, so only measured numbers appear here.

export interface Table {
  title: string;
  note: string;
  head: string[];
  rows: string[][];
}

export const MEASURED_ON = "2026-12-21";

export const TABLES: Table[] = [
  {
    title: "Weapon (boxes)",
    note: "Held-out test split, 1660 images, confidence 0.45 (tuned on the validation split), IoU ≥ 0.5. Knife is reported but never alerts.",
    head: ["Class", "Boxes", "P", "R", "AP50"],
    rows: [
      ["gun", "839", "0.880", "0.762", "0.834"],
      ["heavy-weapon", "1053", "0.921", "0.817", "0.893"],
      ["knife", "29", "1.000", "0.069", "0.127"],
    ],
  },
  {
    title: "Fire / smoke (images)",
    note: "A different source than the training data: an image counts as flagged if any box clears 0.4.",
    head: ["Images", "Precision", "Recall", "False-positive rate"],
    rows: [["171", "0.884", "0.437", "0.060"]],
  },
  {
    title: "False alerts on clips with no weapon or fire",
    note: "Sampled at 2 fps; alerts closer than 10 s count once; a weapon alert needs 2 of the last 3 frames. nofire1: home CCTV at night; nofire2: kitchen with a lit stove; test_vid: traffic.",
    head: ["Module", "Clip", "Minutes", "Frames alerting", "Alert events", "False alerts / min"],
    rows: [
      ["weapon", "nofire1.mp4", "7.3", "0.0%", "0", "0.00"],
      ["fire-smoke", "nofire1.mp4", "7.3", "0.0%", "0", "0.00"],
      ["weapon", "nofire2.mp4", "5.4", "0.5%", "3", "0.55"],
      ["fire-smoke", "nofire2.mp4", "5.4", "1.5%", "2", "0.37"],
      ["weapon", "test_vid.mp4", "1.3", "0.0%", "0", "0.00"],
    ],
  },
  {
    title: "Python CPU latency (CLI / API)",
    note: "Median of 20 warm runs on one image, Intel i7 laptop, CPU only (native ONNX Runtime, not the browser).",
    head: ["Module", "Model", "ms"],
    rows: [
      ["weapon", "`weapon_yolo11n_fp16.onnx`", "52"],
      ["fire-smoke", "`fire_smoke_yolo11n_fp16.onnx`", "49"],
    ],
  },
];
