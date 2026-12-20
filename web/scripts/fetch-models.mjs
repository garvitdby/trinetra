// Download the web app's ONNX models into public/models/ and verify their SHA-256.
// Repo and revision come from the Dockerfile's MODELS_REPO / MODELS_REV, file names and checksums
// from src/config.gen.ts, so the web app and the API always use the same pinned models.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = join(dirname(fileURLToPath(import.meta.url)), "..");
const dockerfile = readFileSync(join(WEB, "..", "Dockerfile"), "utf8");
const arg = (name) => dockerfile.match(new RegExp(`^ARG ${name}=(\\S+)`, "m"))?.[1];
const repo = arg("MODELS_REPO");
const rev = arg("MODELS_REV");
if (!repo || !rev) throw new Error("MODELS_REPO / MODELS_REV not found in Dockerfile");

// config.gen.ts is `export const CONFIG = <JSON> as const;` (scripts/gen_web_config.py).
const gen = readFileSync(join(WEB, "src", "config.gen.ts"), "utf8");
const json = gen.slice(gen.indexOf("{"), gen.lastIndexOf("}") + 1);
const models = Object.values(JSON.parse(json).models).map(({ file, sha256 }) => ({ file, sha256 }));
if (!models.length || models.some((m) => !/^[0-9a-f]{64}$/.test(m.sha256))) {
  throw new Error("bad models in src/config.gen.ts: run python -m scripts.gen_web_config");
}

const dest = join(WEB, "public", "models");
mkdirSync(dest, { recursive: true });
const sha = (buf) => createHash("sha256").update(buf).digest("hex");

for (const { file, sha256 } of models) {
  const target = join(dest, file);
  if (existsSync(target) && sha(readFileSync(target)) === sha256) {
    console.log(`ok      ${file}`);
    continue;
  }
  const url = `https://huggingface.co/${repo}/resolve/${rev}/${file}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (sha(buf) !== sha256) throw new Error(`checksum mismatch for ${file} from ${url}`);
  writeFileSync(`${target}.part`, buf);
  renameSync(`${target}.part`, target);
  console.log(`fetched ${file} (${(buf.length / 2 ** 20).toFixed(1)} MiB)`);
}
