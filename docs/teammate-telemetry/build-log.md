# Teammates from telemetry: how it was built

The code was built on 20 December 2026. The user asked for the full code first and the data work later.

## Decisions

| Decision | Why |
| --- | --- |
| Compare teammates only | Different cars differ in top speed, and a network would learn that instead of style (from the blueprint) |
| Default pair: Norris and Piastri, 2023 to 2025 | Same team for three seasons, so the most laps |
| TracingInsights telemetry | FastF1 needs a paid account (see [docs/README.md](../README.md)). Each lap's `{lap}_tel.json` holds about 700 samples with speed, RPM, gear, throttle, brake, DRS, distance, `rel_distance`, x/y/z and acceleration |
| Practice and qualifying only | Low-fuel push laps with little traffic |
| Laps within 3% of the driver's session best | Keeps flying laps and drops fuel runs, out-laps and cool-down laps |
| 500 points by distance | From the blueprint: the same position means the same corner on every lap |
| Brake turned into 0 or 1 | Some seasons store it as 0 or 100 |
| Test on qualifying, train on practice | The data has one qualifying session (no Q1, Q2 and Q3 split), so we split by session type. Validation is a random fifth of practice sessions |
| Balanced accuracy over five seeds | Driver lap counts may differ, and one run can be lucky |
| Three baselines, including lap time alone | If lap time alone works, the network is spotting pace, not style |
| Small CNN from the blueprint | About 12,000 learnable numbers, so it cannot memorise a few thousand laps |
| Saliency rather than Grad-CAM | Simpler, and works directly on the input positions for the track map |
| PyTorch 2.14 with CUDA 13.0 | RTX 50-series cards need CUDA 12.8 or newer. The default Windows PyPI build is CPU-only |

## Safeguards in the code

- **`data.check()` runs on every build and before training.** It confirms:
  - the shape is 5 × 500;
  - there are no missing or infinite values;
  - every array has the same length;
  - both drivers were in the same team at every event.
- **A session counts only if both drivers ran in it,** so the model cannot learn "who was out that day".
- **Files are checked before caching,** so a half-downloaded file is never saved.
- **Scaling uses training laps only.**

## Tests (11, on made-up laps)

- **Fake laps.** In the generated data, driver 1 brakes 10 points later before every corner. The tests check that:
  - the CNN learns this with over 90% accuracy;
  - the saliency map points at the corners;
  - the lap-time baseline stays near a coin flip.
- **Other checks:**
  - resampling shape;
  - brake converted to 0 or 1;
  - incomplete laps dropped;
  - only clean push laps kept;
  - the data checks catching mistakes;
  - no session in two splits;
  - scaling using training laps only;
  - model output shapes;
  - the whole pipeline writing its output files.

## Not verified yet

Check these on the first real run:

- The exact session folder names for sprint weekends in 2023 to 2025 (`Sprint Qualifying`, `Sprint Shootout`). Missing folders are skipped without an error.
- Whether `status`, `del`, `pin` and `pout` exist in practice-session `laptimes.json`.
- How many laps survive the filters.
