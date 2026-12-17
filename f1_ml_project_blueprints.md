# Formula 1 Machine Learning Projects: Beginner Research Report & Agent Specification

**Target Audience:** Machine Learning Beginners & Downstream Coding Agents  
**Data Era:** Verified through the **2026 Formula 1 Season**  
**Goal:** Assess feasibility, explain ML concepts in plain English, and provide a build-ready specification for three resume-worthy F1 ML projects.

---

## 1. Plain-Language ML Foundations & The 2026 Free F1 Data Ecosystem

### 1.1 Machine Learning in Plain English (Zero Jargon)
Before touching any code, here are the five core concepts you will use across all three projects:

* **Features (Inputs):** The clues you give the computer (e.g., *tire age, current position, speed, track temperature*).
* **Target (Label):** The answer you want the computer to predict (e.g., *did this driver win?*, *what will the next lap time be?*, *which driver drove this lap?*).
* **Train / Validation / Test Split:** Think of studying for an exam. You practice on the **Training** set, check your progress on the **Validation** set, and take the final exam on the **Test** set (races the model has *never* seen before).
* **Data Leakage (Cheating):** Accidentally giving the model clues from the future—like putting Lap 10 of the 2025 Monaco GP in the training set and Lap 11 of the *same* race in the test set. In F1, you must always split by **whole races or whole sessions**.
* **Overfitting vs. Baselines:** **Overfitting** is when a model memorizes past races instead of learning general racing rules. A **Baseline** is a simple, fast model (like Linear Regression or a Decision Tree) you build *first* to prove your fancy neural network is actually worth the extra effort.

#### The Three Architectures You Will Build
1. **GRU (Gated Recurrent Unit — Project 1):** A neural network with a "short-term memory." It reads a race lap by lap (Lap 1 $\rightarrow$ Lap 2 $\rightarrow$ Lap 3...) and updates its belief about who will win as pit stops and overtakes happen.
2. **Regression + Race Simulator (Project 2):** First, a math/ML model learns how many tenths of a second a tire loses per lap. Then, a Python simulator plays out the race thousands of times to see whether a 1-stop or 2-stop plan finishes fastest.
3. **1D CNN (1D Convolutional Neural Network — Project 3):** A neural network that slides a "pattern detector" along a wiggly line (like a driver's speed or throttle trace around a track) to spot unique driving signatures—like late braking or early throttle application.

---

### 1.2 The 2026 Free F1 Data Ecosystem

| Source | Best Used For | Coverage (2026) | Rate Limits & Caching | Key Schemas / Columns |
| :--- | :--- | :--- | :--- | :--- |
| **FastF1** (`fastf1` v3.10+) | **Primary tool for all 3 projects.** Lap times, stints, weather, track status, and car telemetry. | Telemetry & detailed timing: **2018–2026**. Historical results via Jolpica-F1: **1950–2026**. | Free. Pulls from F1 live-timing archives. **Mandatory:** Enable `fastf1.Cache.enable_cache('./cache')` so you only download each session once. | `Laps`: `Driver`, `LapNumber`, `LapTime`, `Compound`, `TyreLife`, `Stint`, `PitInTime`, `PitOutTime`, `TrackStatus`, `Position`.<br>`Telemetry`: `Time`, `Distance`, `Speed`, `Throttle`, `Brake`, `nGear`, `RPM`, `DRS`.<br>`Weather`: `AirTemp`, `TrackTemp`, `Rainfall`. |
| **OpenF1 API** (`openf1.org`) | Clean REST/JSON queries, live-replay prototyping, and lightweight apps without heavy Python objects. | **2023–2026** (all 18 endpoints). | **Free Tier (Historical):** 3 req/sec, 30 req/min, no auth required. (Live streaming requires €9.90/mo Sponsor tier). | `/car_data` (3.7 Hz telemetry), `/laps`, `/stints`, `/pit`, `/position`, `/race_control`, `/weather`. |
| **Jolpica-F1** (`api.jolpi.ca/ergast/f1/`) | Official open-source replacement for the deprecated Ergast API. Historical standings, grid positions, and pre-race driver/team stats. | **1950–2026** | Free, community-hosted. Built directly into FastF1. Cache responses locally. | `races`, `results`, `qualifying`, `driver_standings`, `constructor_standings`, `pit_stops`. |
| **Kaggle F1 Datasets** | Quick tabular CSV prototyping without API calls. | Typically **1950–2024/2025** (community updated). | Unlimited local download. | 14 relational CSVs (Ergast/Jolpica format). Great for Project 1 baselines, lacks high-res telemetry. |

---

### 1.3 Critical Data Constraints (Why Reels Oversimplify Reality)
Before building, you and your agents must account for four real-world F1 data quirks:
1. **Low & Uneven Telemetry Sampling (~3.7 Hz):** Public F1 telemetry (FastF1/OpenF1) is sampled at roughly 3.7 samples per second—not the 100+ Hz teams use. Timestamps are also slightly uneven, so you must resample telemetry onto a uniform **distance grid** (e.g., every 10 meters).
2. **Binary Brake Channel:** In public F1 data, `Brake` is **Boolean (`True`/`False` or `0`/`100`)**, not hydraulic brake pressure. You can see *when* a driver hits and releases the brakes, not *how hard* they press the pedal.
3. **Unobserved Fuel Loads:** Teams never publish exact fuel loads. A car starts a race ~100–110 kg heavier than it finishes, which naturally makes lap times ~0.03s to ~0.06s faster every lap as fuel burns off. If you ignore fuel burn, your tire-wear model will think tires get *faster* as they age!
4. **Regulation Era Shifts (2022–2025 vs. 2026):** The 2026 technical regulations introduced major power-unit, active-aero, and chassis changes. Never mix 2026 telemetry directly with 2022–2025 telemetry without normalizing or separating by season/era.

---

## 2. Project 1: Live Win Probability During a Race (GRU)

### 2.1 Feasibility Verdict: **Feasible (with a critical caveat)**
* **The Challenge:** There are only ~22–24 races per season. Even across 5 seasons (2021–2025), you only have ~110 races—meaning only **~110 race winners** out of ~2,200 driver-race entries (a **5% positive class rate**, or severe class imbalance). Furthermore, F1 has strong **team-dominance bias** (a model might lazily learn "always bet on Verstappen/McLaren").
* **GRU vs. Tabular Baseline:** Because ~110 races is a small dataset for deep learning, a **Gradient Boosted Tree (LightGBM / XGBoost)** trained on lap-by-lap snapshots will often match or beat a GRU. **Best resume strategy:** Build LightGBM first as your baseline, then build the GRU and compare both honestly!

### 2.2 Feature Engineering & Cross-Driver Normalization
For every driver $i$ on lap $t$, compute:
* **Race State:** `position`, `laps_remaining`, `race_progress` ($t / T_{\text{total}}$), `gap_to_leader_sec`, `gap_to_car_ahead_sec`.
* **Tire & Pit State:** `compound_encoded` (Soft/Medium/Hard/Inter/Wet), `tyre_life`, `pit_stops_completed`, `is_pit_in_lap`, `is_pit_out_lap`.
* **Track Context:** `track_status_sc` (Safety Car flag), `track_status_vsc` (Virtual Safety Car flag), `rainfall_flag`.
* **Pre-Race Pace (Crucial):** `grid_position`, `quali_gap_to_pole_sec` (captures car speed without memorizing driver names).

**Cross-Driver Normalization (Summing to 100%):**
If you predict each driver independently, 20 drivers' probabilities might sum to 140% or 60%. Instead, output a raw score (logit) $z_{i,t}$ for each active driver $i$ on lap $t$, mask out retired (DNF) drivers with $-\infty$, and apply **Softmax across all drivers on lap $t$**:
$$P(\text{win}_{i,t}) = \frac{e^{z_{i,t}}}{\sum_{j \in \text{active}} e^{z_{j,t}}}$$

### 2.3 Splitting, Metrics & Live Replay
* **Data Split:** Strictly **GroupKFold / Chronological Split by Race** (e.g., Train: 2021–2024, Val: first half of 2025, Test: second half of 2025 + 2026).
* **Evaluation Metrics:** Do **not** use raw accuracy (predicting "0% for everyone" gives 95% accuracy!). Use:
  * **Multi-class Log Loss (Cross-Entropy):** Punishes confident wrong predictions heavily.
  * **Brier Score:** Measures mean squared error of predicted probabilities.
  * **Calibration Curve (Reliability Diagram):** Checks if drivers given a 30% win chance actually win ~30% of the time.
* **Live Replay:** Save lap-by-lap predictions for a famous chaotic race (e.g., 2024 British GP or 2025 Australian GP) and plot an interactive **Plotly / Streamlit** line chart showing probability swings right after pit stops and Safety Cars.

---

## 3. Project 2: Tire Degradation Modeling & Pit Strategy Simulation

### 3.1 Feasibility Verdict: **Highly Feasible (Best Overall Resume Project)**
This is the most authentic motorsport analytics project because it combines **statistical modeling** with **decision-making simulation**—just like a real F1 pit wall.

### 3.2 Isolating True Tire Wear (Cleaning the Confounders)
Raw lap times are noisy. Before fitting a degradation model, you **must**:
1. **Drop non-representative laps:** Remove Lap 1, pit in-laps, pit out-laps, Safety Car / VSC / Red Flag laps (`TrackStatus != '1'`), and wet laps (unless modeling rain separately).
2. **Filter traffic:** Drop laps where a driver is within `< 1.5s` of the car ahead (dirty air) or laps >107% of the driver's stint median.
3. **Strip out Fuel Burn & Circuit Pace:**
   * Subtract the **circuit/session baseline** (or include a circuit fixed effect).
   * Model **fuel-burn gain** using `race_progress` (typically $-0.03\text{s}$ to $-0.06\text{s}$ per lap).
   * What remains is the **Fuel-Corrected Lap Time Delta** ($\Delta t$), which isolates true tire wear!

### 3.3 Modeling Tire Degradation Curves
Compare three approaches:
1. **Linear / Quadratic Regression (Baseline):** Fits $\Delta t = \beta_0 + \beta_1 \cdot \text{TyreLife} + \beta_2 \cdot \text{TyreLife}^2$ per compound (Soft, Medium, Hard). Simple, interpretable, and guarantees smooth curves.
2. **Generalized Additive Models (GAM / `pygam`):** Captures smooth non-linear wear and sudden "tire cliffs" without overfitting.
3. **Tree Ensembles (LightGBM / XGBoost with Monotonic Constraints):** Incorporates `TrackTemp`, `Circuit`, and `Compound` simultaneously. **Pro tip:** Set a monotonic constraint (`+1`) on `TyreLife` so the tree cannot predict that older tires magically get faster.

### 3.4 Race Strategy Simulator Design
Build a Python simulator that evaluates candidate strategies (e.g., `Medium -> Hard` 1-stop vs. `Soft -> Medium -> Medium` 2-stop):
* **Rules Enforced:** FIA dry-race rule (must use at least **2 different dry compounds**).
* **Pit Loss:** Circuit-specific pit-lane time loss (e.g., ~20–24s under green flag; ~10–12s under Safety Car/VSC).
* **Phase 1 (Deterministic):** Sum predicted lap times + pit-loss penalties across all valid pit-lap combinations to find the fastest 1-stop and 2-stop plans.
* **Phase 2 (Monte Carlo Simulation):** Run 1,000+ simulated races per strategy, injecting random **Safety Car probabilities** (e.g., 35% chance on a given circuit) and lap-time noise ($\sigma \approx 0.2\text{s}$) to compute the **distribution of finishing times** and risk-adjusted optimal strategy.

---

## 4. Project 3: Driver Identification from Telemetry (1D CNN)

### 4.1 Feasibility Verdict: **Feasible — ONLY if scoped to Teammate-vs-Teammate**
* **The Biggest Trap (Car-Performance Confounding):** If you train a 1D CNN to distinguish Max Verstappen (Red Bull) from Alexander Albon (Williams), the CNN will easily get 99% accuracy—**not** because it learned their driving style, but because the Red Bull has a higher top speed on the straights!
* **The Fix:** Scope the classification problem to **teammates in the exact same car** (e.g., *Norris vs. Piastri* at McLaren, or *Leclerc vs. Hamilton* at Ferrari in 2025/2026). This forces the 1D CNN to learn genuine driving style: braking points, throttle modulation, gear-shift timing, and corner minimum speed.

### 4.2 Telemetry Preprocessing Best Practices
1. **Select Clean Laps:** Use **Qualifying (Q1/Q2/Q3)** and clean **Practice (FP2/FP3)** flying laps first (low fuel, push laps, minimal traffic). Optionally add clean race laps later.
2. **Resample onto a Uniform Distance Grid:** Never feed raw time-indexed telemetry into a 1D CNN (faster drivers finish the lap in fewer time steps). Interpolate every lap onto a fixed distance grid of $L = 500$ or $L = 1000$ evenly spaced points from `0%` to `100%` of track distance (`RelativeDistance`).
3. **Channels ($C = 5$):** `Speed`, `Throttle`, `Brake` (0/1), `nGear`, `RPM`. Standardize each channel (`z-score` or `MinMax`) using **training-set statistics only**.
4. **Input Tensor Shape:** `(Batch_Size, Channels=5, Sequence_Length=500)`.

### 4.3 Compact 1D CNN, Session-Aware Splits & Interpretability
* **Architecture:** Keep it small so it doesn't overfit:
  * `Conv1d(5 -> 32, kernel_size=7)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)`
  * `Conv1d(32 -> 64, kernel_size=5)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)`
  * `AdaptiveAvgPool1d(1)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Linear(64 -> 2)`
* **Session-Aware Splitting:** Train on FP2 + FP3 + Q1/Q2, and test on Q3 (or train on 2024 races at a circuit and test on 2025 at the same circuit). Never randomly shuffle laps from the same session into train and test.
* **Interpretability (Saliency Maps / Grad-CAM):** Compute the gradient of the predicted driver score with respect to the input telemetry and overlay it onto a **2D circuit map** (`X`, `Y` coordinates from FastF1). Highlighting the exact corners where the CNN tells teammates apart is an unforgettable portfolio visual!

---

## 5. Curated GitHub Repositories & Learning Resources

| Repository | Focus | Maintenance / Relevance | Why It's Useful for You |
| :--- | :--- | :--- | :--- |
| **`theOehrly/Fast-F1`** | Official FastF1 Python library | Active (v3.10.0, 5.6k+ stars, supports 2026 & Pandas 3.0) | Check the `/examples` folder for official telemetry plotting, lap filtering, and caching patterns. |
| **`jolpica/jolpica-f1`** | Open-source Ergast API replacement | Active (2026 season live, ~1k stars) | Reference for historical F1 schemas, standings, and pre-race feature tables. |
| **`Pranav1011/pitwall`** | Tire degradation & Monte Carlo pit strategy | Active, rigorous motorsport analytics | Gold-standard reference for **Project 2**: shows exact fuel-burn stripping, compound curves, and automated sanity tests. |
| **`AgustinNari/f1-strategy-simulator`** | Interactive F1 race strategy simulator | Beginner-friendly Streamlit + FastF1 app | Great UI/UX inspiration for turning **Project 2** into an interactive web app. |
| **`heyisula/f1`** | F1 race winner prediction + Flask app | Clean tabular ML pipeline (XGBoost/RF) | Good reference for **Project 1's** tabular baseline, class imbalance handling, and avoiding data leakage. |
| **`Lanthanum89/F1-2025-ML-Champion-Predictor`** | Ensemble ML + calibration curves | Recent, well-structured | Useful reference for **Project 1's** probability calibration curves and backtesting setup. |

---

## 6. Beginner Roadmap & Agent-Ready Technical Specification

### 6.1 Recommended Build Order (Easiest $\rightarrow$ Hardest)
1. **Start with Project 2 (Tire Degradation & Pit Strategy):** Easiest data pipeline, most forgiving math (regression + simulation), highest immediate "wow" factor for resumes.
2. **Move to Project 3 (Driver ID with 1D CNN):** Teaches PyTorch, tensor shapes, and deep learning interpretability on a clean, bounded problem (2 teammates at 1 circuit first).
3. **Finish with Project 1 (Live Win Probability GRU):** Hardest problem due to multi-driver state tracking, severe class imbalance, and sequence modeling.

---

### 6.2 Standardized Tech Stack (Python 3.11+)
```text
fastf1>=3.10.0
pandas>=2.2.0
numpy>=1.26.0
scipy>=1.13.0
scikit-learn>=1.5.0
lightgbm>=4.3.0
torch>=2.3.0
plotly>=5.22.0
streamlit>=1.36.0
pytest>=8.2.0
```

---

### 6.3 Monorepo Directory Layout (For Coding Agents)
```text
f1-ml-portfolio/
├── cache/                       # FastF1 local cache (gitignored)
├── data/
│   ├── raw/                     # Downloaded parquet/csv snapshots
│   └── processed/               # Cleaned, feature-engineered datasets
├── src/
│   ├── common/
│   │   ├── fastf1_loader.py     # Cached session loader & retry wrapper
│   │   └── splits.py            # Race-grouped & session-aware splitters
│   ├── project2_strategy/
│   │   ├── preprocess.py        # Fuel correction & clean-lap filtering
│   │   ├── deg_model.py         # Poly/LightGBM tire degradation models
│   │   └── simulator.py         # Deterministic & Monte Carlo pit simulator
│   ├── project3_telemetry_cnn/
│   │   ├── resample.py          # Uniform distance-grid interpolation
│   │   ├── model.py             # Compact 1D CNN + Grad-CAM saliency
│   │   └── train.py             # Teammate classification training loop
│   └── project1_win_prob/
│       ├── features.py          # Lap-by-lap race state & pre-race pace
│       ├── baseline_lgbm.py     # LightGBM tabular baseline
│       └── model_gru.py         # PyTorch GRU + cross-driver Softmax
├── apps/
│   └── dashboard.py             # Streamlit interactive replay & strategy UI
├── tests/
│   ├── test_data_contracts.py   # Schema & leakage prevention tests
│   ├── test_strategy_sim.py     # Monotonicity & pit-loss sanity tests
│   └── test_models.py           # Tensor shape & probability sum=1.0 tests
└── requirements.txt
```

---

### 6.4 Dataset Schema Contracts (Agent Guardrails)
* **`laps_clean.parquet` (Projects 1 & 2):** Must contain `Season (int)`, `Round (int)`, `Circuit (str)`, `Driver (str)`, `LapNumber (int)`, `LapTimeSec (float)`, `Compound (str)`, `TyreLife (int)`, `Position (int)`, `TrackStatus (str)`, `IsCleanLap (bool)`. No `NaN` in `LapTimeSec` where `IsCleanLap == True`.
* **`telemetry_grid.npz` (Project 3):** Numpy archive containing `X` with shape `(N_laps, 5, 500)` (`float32`), `y` with shape `(N_laps,)` (`int64`), and `session_id` (`str` array) for session-aware splitting.

---

### 6.5 Automated Validation Tests (Must Pass Before Shipping)
Coding agents **must** implement and pass these `pytest` checks before marking any phase complete:
1. **No Data Leakage (`test_no_race_overlap`):** Assert `set(train_race_ids).isdisjoint(set(test_race_ids))` for Project 1, and `set(train_sessions).isdisjoint(set(test_sessions))` for Project 3.
2. **Probability Conservation (`test_win_probs_sum_to_one`):** For every race and every lap $t$ in Project 1, assert `abs(sum(active_driver_probs) - 1.0) < 1e-5` and `retired_driver_prob == 0.0`.
3. **Degradation Monotonicity (`test_tire_wear_monotonic`):** In Project 2, assert that predicted lap time at `TyreLife = 20` is strictly greater than at `TyreLife = 5` for the same compound and circuit.
4. **Simulator Sanity (`test_simulator_zero_deg`):** If tire degradation is set to `0.0` and pit loss is `22.0s`, the simulator must choose the minimum legal number of stops (1-stop).
5. **Telemetry Grid Integrity (`test_cnn_input_shape`):** Assert resampled telemetry has exact shape `(N, 5, 500)`, contains zero `NaN`/`Inf` values, and only includes drivers from the same constructor (teammates).