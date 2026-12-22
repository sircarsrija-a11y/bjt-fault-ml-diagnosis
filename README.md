# BJT Voltage-Divider Bias Fault Diagnosis & Drift Estimation (LTspice + ML)

An analog circuit diagnostics project combining **LTspice 24** Monte Carlo simulations with **Python (`scikit-learn`)** to classify soft resistor drifts and hard faults, benchmark machine learning against analytical circuit theory (unloaded and loaded KCL models), and test out-of-range and thermal extrapolation on a `2N2222` NPN voltage-divider bias stage.

**Tools:** LTspice 24 · Python · NumPy · Pandas · Matplotlib · scikit-learn · Google Colab

---

## Circuit Under Test

![LTspice BJT Voltage-Divider Bias Schematic](assets/schematic.png)

Common-emitter voltage-divider bias network (`V1 = 12 V`, `Q1 = 2N2222`) simulated with **±5% uniform component tolerances** via LTspice's `mc(value, 0.05)` directive:

| Component | Nominal Value | Tolerance Model |
| :--- | :---: | :--- |
| `V1` (Supply) | `12 V` | Fixed DC |
| `R1` (Upper Divider) | `47 kΩ` | `{mc(47k, 0.05)}` |
| `R2` (Lower Divider) | `10 kΩ` | `{mc(10k, 0.05)}` |
| `RC` (Collector) | `2.2 kΩ` | `{mc(2.2k, 0.05)}` |
| `RE` (Emitter) | `1 kΩ` | `{mc(1k, 0.05)}` |

**ML Input Features (`X`):** `[V_B, V_C, V_E]` — chosen to match accessible DC multimeter probe points without breaking circuit traces to measure branch currents.

---

## What Changed in v2.0

In **v1.0**, a 3-class `R1`-only drift baseline (`±20%`, 900 samples) hit `100.00%` accuracy and `Poly (deg 2)` cut continuous `R1` estimation RMSE by `36.5%` versus the *unloaded* voltage-divider formula (`2139.1 Ω → 1357.5 Ω`). However, two sharp flaws remained:
1. A single `V_E` threshold already separated `R1`-only drifts, making multi-probe ML unnecessary.
2. Comparing ML against an unloaded divider equation (`I_B = 0`) flattered ML with a weak baseline.

**v2.0** closes those gaps with a single continuous 2,700-run Monte Carlo stream (avoiding repeated `mc()` seeds), overlapping `R2` drifts, four hard faults spanning cutoff and saturation, a **loaded KCL physics baseline (`β = 200`)**, **5-fold cross-validation**, an **out-of-range extrapolation test (`70–90 kΩ`)**, and a **`0–70°C` temperature drift check**.

---

## v2.0 Experiment 1: 9-Class Soft-Drift & Hard-Fault Diagnosis

Generated with `.step param run 1 2700 1` and `table()` class indexing (**2,700 samples**, 300 per class, `0` missing values, stratified **80/20** holdout + **5-fold stratified CV**):

| Class | Fault Condition | Mean `V_B` (V) | Mean `V_C` (V) | Mean `V_E` (V) | Mean `V_BE` (V) | Region |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `R1_Low` | `R1 = 37.6 kΩ` (−20%) | 2.450 | 8.092 | 1.781 | 0.669 | Active |
| `Healthy` | Nominal | 2.055 | 8.947 | 1.393 | 0.662 | Active |
| `R1_High` | `R1 = 56.4 kΩ` (+20%) | 1.765 | 9.568 | 1.109 | 0.656 | Active |
| `R2_Low` | `R2 = 8 kΩ` (−20%) | 1.711 | 9.681 | 1.056 | 0.655 | Active *(overlaps `R1_High`)* |
| `R2_High` | `R2 = 12 kΩ` (+20%) | 2.367 | 8.268 | 1.699 | 0.668 | Active *(overlaps `R1_Low`)* |
| `R1_Open` | `R1 = 10 MΩ` | 0.012 | 12.000 | 0.000 | 0.012 | Cutoff |
| `R2_Open` | `R2 = 10 MΩ` | 4.527 | 3.894 | 3.832 | 0.695 | Saturation |
| `RC_Open` | `RC = 10 MΩ` | 0.803 | 0.167 | 0.159 | 0.644 | Deep saturation |
| `RE_Short` | `RE = 1 Ω` | 0.710 | 0.078 | 0.006 | 0.705 | Hard saturation |

![v2.0 9-Class Fault Clusters and V_BE Breakdown](assets/v2_fault_clusters.png)

### Confusion Matrices & Class Collisions (540 Holdout Samples)

![v2.0 9-Class Confusion Matrices](assets/v2_confusion_matrices.png)

- **Hard faults & `Healthy`:** `R1_Open`, `R2_Open`, `RC_Open`, `RE_Short`, and `Healthy` all achieved **`60/60`** across all three classifiers.
- **Physical overlap ceiling:** Every misclassification occurred strictly between competing divider ratios — **`R1_High ↔ R2_Low`** (`V_B` means only `54 mV` apart) and **`R1_Low ↔ R2_High`** (`83 mV` apart).
- **Decision Tree collapse:** `Decision Tree (depth=6)` reached `81.1%` overall by predicting all `60` `R2_High` test samples as `R1_Low` (`0/60` recall on `R2_High`), whereas `Logistic Regression` (`83.0%`) and `k-NN (k=5)` (`84.1%`) split the overlapping boundary more evenly.

### Multi-Probe Ablation (5-Fold Stratified CV Accuracy)

Unlike v1.0 (where the tree used only `V_E`), the v2.0 Decision Tree assigned meaningful weight to all three nodes: **`V_E: 0.510`**, **`V_C: 0.327`**, **`V_B: 0.163`**.

| Input Probes | Logistic Regression (5-Fold CV) | k-NN, `k=5` (5-Fold CV) |
| :--- | :---: | :---: |
| `V_E` only | 73.89% | 83.52% |
| `V_B` only | 83.85% | 83.81% |
| `V_B + V_C` | 84.30% | 82.26% |
| **`V_B + V_C + V_E`** | **84.70%** | **82.22%** |

Logistic Regression gains **+10.81 points** moving from `V_E` alone to all three probes (since `V_E` sits near `0 V` for both `R1_Open` and `RE_Short`), and **5-fold CV puts Logistic Regression ahead of `k-NN`** despite the opposite order on the single holdout split. Slightly lower `k-NN` scores with extra probes reflect `RC`/`RE` tolerance noise entering Euclidean distances inside the overlapping active band.

### Measurement Noise Robustness (20 Random Draws per `σ`)

| Model | `0.00 V` | `0.01 V` | `0.02 V` | `0.05 V` | `0.08 V` | `0.12 V` | `0.20 V` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 83.0% | 82.8% | 83.2% | 81.5% | 78.4% | 74.5% | 67.8% |
| k-NN (`k=5`) | 84.1% | 83.3% | 83.6% | 81.4% | 78.9% | 74.2% | 67.8% |
| Decision Tree (`depth=6`) | 81.1% | 80.7% | 80.2% | 74.2% | 67.9% | 61.7% | 54.8% |

![v2.0 Noise Robustness Curves](assets/v2_noise_robustness.png)

Axis-aligned tree splits prove brittle under measurement noise, losing **6.0 percentage points** from `0.02 V → 0.05 V` (`80.2% → 74.2%`) and trailing both smooth classifiers by **13.0 points** at `0.20 V`.

---

## v2.0 Experiment 2: Loaded Physics Baseline & Extrapolation (`25–90 kΩ`)

`R1` was swept from **`25 kΩ` to `90 kΩ`** in `50 Ω` steps (**1,301 samples**, `0` missing values) with `±5%` Monte Carlo tolerances on `R2`, `RC`, and `RE`. Models were evaluated with **5-fold CV inside `25–70 kΩ`** (`901` rows) and tested for **extrapolation on `70.05–90 kΩ`** (`400` rows).

The upgraded zero-training analytical baseline estimates base current via $I_B \approx V_E / ((\beta + 1) R_E)$ ($\beta = 200$) and solves KCL at the base node:

$$R_1 = \frac{V_{CC} - V_B}{\frac{V_B}{R_2} + I_B}$$

| Model | In-Range CV RMSE (`Ω`) | CV MAE (`Ω`) | CV `R²` | Extrap RMSE, `70–90 kΩ` (`Ω`) |
| :--- | :---: | :---: | :---: | :---: |
| Unloaded Formula (`I_B = 0`) | 2044.1 | 1618.0 | 0.9753 | 3013.2 |
| **Loaded Formula (`β = 200`)** | **1372.0** | **1140.8** | **0.9889** | **2270.0** |
| Linear (`deg 1`) | 1694.2 | 1384.9 | 0.9830 | 3766.9 |
| Poly (`deg 2`) | 1347.4 | 1113.8 | 0.9893 | 5587.9 |
| Poly (`deg 3`) | 1333.3 | 1100.3 | 0.9895 | 8483.6 |
| Poly (`deg 4`) | 1347.6 | 1115.8 | 0.9893 | 15009.3 |
| Poly (`deg 5`) | 1351.2 | 1117.6 | 0.9892 | 13373.7 |

![v2.0 Continuous Regression and Extrapolation](assets/v2_regression_extrapolation.png)

### Key Takeaways
- **Strong baselines erase most of the ML gap:** Against the *unloaded* formula (`2044.1 Ω`), `Poly (deg 2)` looks **34.1%** better. Against the **loaded KCL formula (`1372.0 Ω`, zero training data)**, `Poly (deg 2)` trims only **`24.6 Ω` (~1.8%)** and `Poly (deg 3)` only **`38.7 Ω` (~2.8%)** — both sit directly on the irreducible `±5%` `R2` tolerance floor.
- **Extrapolation heavily favors physics:** Outside the `25–70 kΩ` training window, `Poly (deg 2)` degrades to **`5587.9 Ω` (2.46× worse)** than the loaded formula, `deg 4` blows up to **`15009.3 Ω` (6.61× worse)**, and `deg 5` curls backward toward lower predicted resistance.

---

## v2.0 Experiment 3: Temperature Drift Stress Test (`0–70°C`)

Nominal resistors (`47k`, `10k`, `2.2k`, `1k`, no `mc()`) swept via `.step temp 0 70 1` (**71 points**):

- **Device physics:** Fitted $dV_{BE}/dT = \mathbf{-1.72\text{ mV/°C}}$, shifting `V_C` down by **`0.296 V`** (`9.073 V → 8.777 V`).
- **Classifier stability:** Room-temp Logistic Regression classified **`71/71`** points as `Healthy` (thermal shift stayed inside the `±5%` resistor tolerance band).
- **Regressor failure mode:** The **Loaded Formula (`β = 200`)** stayed nearly flat at **`~47 kΩ`** from `0°C` to `70°C`, whereas **`Poly (deg 2)`** plunged into **negative resistances** (roughly `−120 kΩ` at `0°C` and past `−300 kΩ` at `70°C`). Because training rows at `27°C` kept `V_B` and `V_E` tightly collinear, shifting `V_BE` perpendicular to that line caused the quadratic cross-terms to diverge catastrophically.

![v2.0 Temperature Drift and Polynomial Collapse](assets/v2_temperature_drift.png)

---

## Archived v1.0 Baseline

`v1.0` (`notebooks/bjt_fault_and_regression.ipynb`, `data/bjt_fault_dataset.csv`, `data/bjt_r1_sweep.csv`, and `assets/fault_clusters.png`, `confusion_matrices.png`, `noise_robustness.png`, `regression_comparison.png`) remains preserved in the repository:
- **3-class `R1` ±20% (900 samples):** `100.00%` clean accuracy across all models; Logistic Regression held `99.44%` at `0.02 V` noise (`91.11%` at `0.12 V`).
- **`25–70 kΩ` sweep (301 samples):** `Poly (deg 2)` achieved Test `RMSE = 1357.5 Ω` (`R² = 0.9896`) vs. `2139.1 Ω` for the unloaded divider formula (−36.5%).

---

## Repository Structure

```text
bjt-fault-ml-diagnosis/
├── README.md
├── notebooks/
│   ├── bjt_fault_and_regression.ipynb   # v1.0 baseline
│   └── bjt_v2_analysis.ipynb            # v2.0 full analysis
├── ltspice/
│   ├── bjt_bias_healthy.asc             # v1.0
│   ├── bjt_R1_high.asc                  # v1.0
│   ├── bjt_v2_faults.asc                # 2,700-run 9-class table sweep
│   ├── bjt_v2_r1_sweep.asc              # 25–90 kΩ continuous sweep
│   └── bjt_v2_temp_sweep.asc            # 0–70°C temperature sweep
├── data/
│   ├── bjt_fault_dataset.csv            # v1.0 (900 rows)
│   ├── bjt_r1_sweep.csv                 # v1.0 (301 rows)
│   ├── bjt_v2_fault_dataset.csv         # v2.0 (2,700 rows)
│   ├── bjt_v2_r1_sweep.csv              # v2.0 (1,301 rows)
│   └── bjt_v2_temp_sweep.csv            # v2.0 (71 rows)
└── assets/
    ├── schematic.png
    ├── fault_clusters.png               # v1.0
    ├── confusion_matrices.png           # v1.0
    ├── noise_robustness.png             # v1.0
    ├── regression_comparison.png        # v1.0
    ├── v2_fault_clusters.png            # v2.0
    ├── v2_confusion_matrices.png        # v2.0
    ├── v2_noise_robustness.png          # v2.0
    ├── v2_regression_extrapolation.png  # v2.0
    └── v2_temperature_drift.png         # v2.0

---

## Reproducing v2.0

1. Open `ltspice/bjt_v2_faults.asc`, `bjt_v2_r1_sweep.asc`, and `bjt_v2_temp_sweep.asc` in LTspice 24, run each `.op` sweep, and export `V(n002)`, `V(p001)`, and `V(p002)` as text (`bjt_v2_faults.txt`, `bjt_v2_r1_sweep.txt`, `bjt_v2_temp_sweep.txt`).
2. Open `notebooks/bjt_v2_analysis.ipynb` in Google Colab, upload the three `.txt` files, and run Cells 1–4.
3. **Without LTspice:** Download the cleaned CSVs in `data/` (`bjt_v2_fault_dataset.csv`, `bjt_v2_r1_sweep.csv`, `bjt_v2_temp_sweep.csv`) to reproduce the figures via the export cell directly or inspect the exact dataset used for the reported metrics.

---

## Next Steps (v3.0 Roadmap)

- Validate trained models and the loaded KCL equation against ~30 physical `2N2222` breadboard multimeter readings (sim-to-real transfer).
- Vary transistor $\beta$ ($h_{FE}$) alongside resistor tolerances and test physics-informed / ratio features (`V_B / V_E`, `V_BE`, `V_C`).
- Add AC-domain faults (open emitter bypass capacitor `C_E`) that remain invisible to DC Q-point probing.

---

## Author

**Srija Sircar** · B.Tech ECE, NIT Jamshedpur · [GitHub](https://github.com/sircarsrija-a11y)
