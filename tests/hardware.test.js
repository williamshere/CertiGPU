import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  normalizeSettings,
  DEFAULT_SETTINGS,
  optimizationScript,
  readSaved,
  summarizeReports,
} from "../src/hardware.js";

test("settings bound unsafe input and normalize persisted types", () => {
  assert.equal(normalizeSettings({ threads: 0 }).threads, 1);
  assert.deepEqual(
    normalizeSettings({
      duration: -50,
      threads: 9999,
      intensity: 1000,
      temperatureLimit: 100,
      sampleMs: 1,
      units: "kelvin",
      theme: "unknown",
    }),
    {
      ...DEFAULT_SETTINGS,
      duration: 60,
      threads: 256,
      intensity: 100,
      temperatureLimit: 92,
    },
  );
  assert.equal(
    normalizeSettings({ duration: "300", saveReports: false }).duration,
    300,
  );
  assert.equal(normalizeSettings({ saveReports: false }).saveReports, false);
  assert.equal(
    normalizeSettings({ temperatureLimit: "invalid" }).temperatureLimit,
    85,
  );
});

test("uncapped load settings survive normalization", () => {
  // 100% intensity is the uncapped mode; the native backend clamps threads
  // to logical CPUs, so settings validation only needs a wide bound.
  assert.equal(normalizeSettings({ intensity: 100 }).intensity, 100);
  assert.equal(normalizeSettings({ threads: 64 }).threads, 64);
  assert.equal(normalizeSettings({ threads: 9999 }).threads, 256);
});
test("unavailable or corrupt storage falls back without breaking startup", () => {
  globalThis.localStorage = { getItem: () => "{invalid json" };
  assert.deepEqual(readSaved("settings", DEFAULT_SETTINGS), DEFAULT_SETTINGS);
  globalThis.localStorage = {
    getItem: () => {
      throw new Error("disabled");
    },
  };
  assert.deepEqual(readSaved("settings", DEFAULT_SETTINGS), DEFAULT_SETTINGS);
  delete globalThis.localStorage;
});
function findWorkingBash() {
  const candidates = process.platform === "win32"
    ? ["C:\\Program Files\\Git\\bin\\bash.exe", "bash"]
    : ["bash"];
  for (const bin of candidates) {
    const probe = spawnSync(bin, ["-c", "exit 0"], { encoding: "utf8" });
    if (probe.status === 0) return bin;
  }
  return null;
}

test("generated Linux scripts parse for both profiles and preserve rollback before writes", (t) => {
  const bash = findWorkingBash();
  if (!bash) {
    t.skip("No working bash binary available in this environment");
    return;
  }
  for (const profile of ["performance", "balanced"]) {
    const script = optimizationScript("linux", profile);
    const result = spawnSync(bash, ["-n"], {
      input: script,
      encoding: "utf8",
    });
    assert.equal(result.status, 0, result.stderr);
    assert.ok(
      script.indexOf('cat "$policy/scaling_governor" >') <
        script.indexOf("printf"),
    );
    assert.ok(script.includes("${policy##*/}"));
    assert.ok(script.includes("scaling_available_governors"));
  }
});
test("Windows scripts stop on missing plans and include rollback for both profiles", () => {
  for (const profile of ["performance", "balanced"]) {
    const script = optimizationScript("windows", profile);
    assert.ok(
      script.indexOf("Set-Content -Path $state") <
        script.indexOf("powercfg /setactive"),
    );
    assert.ok(script.includes("if ($LASTEXITCODE -ne 0)"));
    assert.ok(script.includes("powercfg /setactive (Get-Content $state)"));
  }
});

test("summarizeReports ignores demo/stopped runs for clean rate", () => {
  const s = summarizeReports([
    { verdict: "PASSED", elapsed_secs: 120, avg_temp: 70 },
    { verdict: "FAILED", cpu_errors: 2, elapsed_secs: 60, avg_temp: 80 },
    { verdict: "COMPLETED · DEMO", elapsed_secs: 60 },
  ]);
  assert.deepEqual(s, { total: 3, cleanRate: 50, testedMinutes: 4, hottestAvg: 80 });
  assert.equal(summarizeReports([]).cleanRate, null);
});
