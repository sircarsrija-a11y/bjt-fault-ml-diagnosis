# BJT Voltage-Divider Bias Fault Detection & Drift Estimation (LTspice + ML)

An analog circuit diagnostics project combining **LTspice 24** Monte Carlo simulations with **Python (`scikit-learn`)** to classify soft resistor drift and continuously estimate resistance `R1` from DC node voltages (`V_B`, `V_C`, `V_E`) on a `2N2222` NPN voltage-divider bias stage.

**Tools:** LTspice 24 · Python · NumPy · Pandas · Matplotlib · scikit-learn · Google Colab

---

## Circuit Under Test

![LTspice BJT Voltage-Divider Bias Schematic](assets/schematic.png)

A standard common-emitter voltage-divider bias network (`V1 = 12 V`, `Q1 = 2N2222`) simulated with **±5% uniform component tolerances** via LTspice's `mc(value, 0.05)` directive:

| Component | Nominal Value | Tolerance Model |
| :--- | :---: | :--- |
| `V1` (Supply) | `12 V` | Fixed DC |
| `R1` (Upper Divider) | `47 kΩ` | `{mc(47k, 0.05)}` |
| `R2` (Lower Divider) | `10 kΩ` | `{mc(10k, 0.05)}` |
| `RC` (Collector) | `2.2 kΩ` | `{mc(2.2k, 0.05)}` |
| `RE` (Emitter) | `1 kΩ` | `{mc(1k, 0.05)}` |

**Nominal DC Operating Point (`.op`, no tolerance spread):**
- `V_B = 1.9298 V` (`V(n002)`) | `V_C = 9.01944 V` (`V(p001)`) | `V_E = 1.26902 V` (`V(p002)`)
- `I_B = 6.15 µA` | `I_C = 1.31 mA` | `|I_E| = 1.32 mA`

**ML Input Features (`X`):** `[V_B, V_C, V_E]` — chosen to mirror accessible multimeter probe points rather than breaking circuit traces to measure branch currents.

---

## Experiment 1: Soft-Drift Classification Baseline

Three operating classes were generated using `.step param run 1 300 1` in LTspice (**900 total samples**, 300 per class, 0 missing values, stratified **80/20** train/test split):
- **`R1_Low`:** `R1 = {mc(37.6k, 0.05)}` (−20% drift, stays in active region)
- **`Healthy`:** `R1 = {mc(47k, 0.05)}` (nominal)
- **`R1_High`:** `R1 = {mc(56.4k, 0.05)}` (+20% drift, stays in active region)

![BJT Fault Clusters](assets/fault_clusters.png)

### Classification Results (180 Test Samples)

| Model | Test Accuracy | Precision / Recall / F1 |
| :--- | :---: | :---: |
| Logistic Regression (`StandardScaler`) | **100.00%** | 1.00 / 1.00 / 1.00 |
| k-NN (`k=5`, `StandardScaler`) | **100.00%** | 1.00 / 1.00 / 1.00 |
| Decision Tree (`max_depth=4`) | **100.00%** | 1.00 / 1.00 / 1.00 |

![Confusion Matrices](assets/confusion_matrices.png)

### Robustness to Measurement Noise (Logistic Regression)

Adding zero-mean Gaussian noise to the test voltages simulates multimeter/ADC uncertainty:

| Noise Std Dev (V) | Test Accuracy |
| :---: | :---: |
| `0.00 V` | 100.00% |
| `0.02 V` | 99.44% |
| `0.05 V` | 98.33% |
| `0.08 V` | 96.67% |
| `0.12 V` | 91.11% |

![Noise Robustness Curve](assets/noise_robustness.png)

### Electrical & ML Takeaways
- **Redundant probes in the active region:** Because all three classes stay strictly in the forward-active region, `V_B − V_E` remains tightly pinned near `0.67 V`, making `V_C vs. V_B` and `V_C vs. V_E` nearly identical projections.
- **Decision Tree overfitting & why `100%` is a warning sign:** Inspecting `export_text()` revealed that the tree ignored `V_B` and `V_C` completely, relying only on `V_E` — and carved out a tiny ~`10 mV` split between `1.24 V` and `1.25 V` along the `Healthy`/`R1_High` border. A simple threshold rule matches ML on well-separated `±20%` `R1`-only drift; harder overlapping faults are needed to require multi-probe ML.
- **Warm-up discrete regression check:** Fitting `LinearRegression` directly to the three discrete nominal labels (`37.6 kΩ`, `47 kΩ`, `56.4 kΩ`) achieved `MAE = 1641.1 Ω`, `RMSE = 1981.9 Ω`, and `R² = 0.9333` — motivating a proper continuous sweep in Experiment 2.

---

## Experiment 2: Continuous `R1` Estimation (Physics Formula vs. Regression)

To evaluate regression on a true continuous target, `R1` was swept from **`25 kΩ` to `70 kΩ`** in `150 Ω` steps (`.step param r1val 25k 70k 150`, **301 samples**, 0 missing values, **80/20** split) while keeping `±5%` Monte Carlo tolerances on `R2`, `RC`, and `RE`.

### Benchmark Results

| Model | Features | Train RMSE | Test RMSE | Test MAE | Test `R²` | RMSE vs. Formula |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Unloaded Divider Formula (`I_B = 0`) | 1 (`V_B`) | — | 2139.1 Ω | 1707.2 Ω | 0.9742 | Baseline |
| Linear Regression (`deg 1`) | 3 | 1647.5 Ω | 1637.8 Ω | 1348.4 Ω | 0.9849 | −23.4% |
| **Polynomial Regression (`deg 2`)** | **9** | **1342.9 Ω** | **1357.5 Ω** | **1101.2 Ω** | **0.9896** | **−36.5%** |
| Polynomial Regression (`deg 3`) | 19 | 1308.4 Ω | 1364.0 Ω | 1094.4 Ω | 0.9895 | −36.2% |
| Polynomial Regression (`deg 4`) | 34 | 1270.7 Ω | 1333.1 Ω | 1118.9 Ω | 0.9900 | −37.7% |
| Polynomial Regression (`deg 5`) | 55 | 1223.6 Ω | 1447.9 Ω | 1182.7 Ω | 0.9882 | −32.3% |

![Regression Comparison and Residual Plots](assets/regression_comparison.png)

### Key Insights
- **Beating the unloaded physics baseline:** Ignoring base current (`I_B`) biases the textbook divider equation `R2 · (Vcc / V_B − 1)` systematically high across the sweep. **`Poly (deg 2)`** captures the hyperbolic `1 / V_B` curvature and compensates for base loading simultaneously, cutting Test RMSE by **36.5%** (`2139.1 Ω → 1357.5 Ω`) and Test MAE by **35.5%** (`1707.2 Ω → 1101.2 Ω`).
- **Bias–variance sweet spot at `deg 2`:** `Linear (deg 1)` exhibits a clear U-shaped residual bow (underfitting), while `Poly (deg 2)` flattens the error around zero with only a `14.6 Ω` Train–Test RMSE gap. By `deg 5` (55 features on ~240 training points), overfitting pushes the Train–Test gap to **`224.3 Ω`**.
- **Physical tolerance floor & heteroscedasticity:** Uniform `±5%` uncertainty on unmeasured `R2` introduces a `~2.89%` standard deviation, placing an irreducible error floor near `~1.37 kΩ` at mid-sweep (`47.5 kΩ`) — closely matching `Poly (deg 2)`'s `1357.5 Ω` RMSE. The widening fan in the `deg 2` residual plot reflects `ΔR1 ≈ R1 · (ΔR2 / R2)`.
- **Device physics visible in data:** Across the sweep, `V_B − V_E` rises slightly from `~0.661 V` at `47 kΩ` to `~0.680–0.683 V` near `25 kΩ`, reflecting the real `2N2222` exponential `I_C–V_BE` characteristic in SPICE.

---

## Reproducing the Results

1. Open `ltspice/bjt_R1_high.asc` in LTspice 24 with `mc(value, 0.05)` set on all healthy resistors.
2. Run `.step param run 1 300 1` with `.op` for each class (`37.6k`, `47k`, `56.4k`) and export `V(n002)`, `V(p001)`, `V(p002)` as text; for Experiment 2, set `R1 = {r1val}` and run `.step param r1val 25k 70k 150`.
3. Open `notebooks/bjt_fault_and_regression.ipynb` in Google Colab, upload the exported datasets (or use the cleaned CSVs in `data/`), and run all cells.

---

## Roadmap (v2.0)

- Add overlapping **`R2_High` / `R2_Low`** soft drifts (competing Thevenin divider ratios) to study multi-class confusion matrices.
- Add catastrophic hard faults (`R1_Open`, `R2_Open`, `RC_Open`, `RE_Short`) covering cutoff and saturation regions where all three probe voltages become essential.
- Extend to AC analysis (open emitter bypass capacitor `C_E`) — faults invisible to DC Q-point checks.
- Validate predictions against a physical `2N2222` breadboard build and multimeter readings.

---

## Author

**Srija Sircar** · B.Tech ECE, NIT Jamshedpur · [GitHub](https://github.com/sircarsrija-a11y)
