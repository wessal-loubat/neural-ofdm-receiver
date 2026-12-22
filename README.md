# Neural OFDM Receiver — learned channel estimation vs. LS/LMMSE on 3GPP channels

**Key result:** on a 5G NR-like OFDM link (3GPP CDL-C, 16-QAM, LDPC rate 1/2), a CNN channel estimator that refines LS needs **2.4 dB less Eb/N0 than LS at BLER = 10⁻¹** and is **0.8 dB from perfect CSI**.
The gain over LS holds from 0 to 30 m/s without retraining (≥ 2.3 dB).
A full neural receiver (received grid → LLRs) reaches BLER = 10⁻¹ at 1.42 dB but shows an error floor near 10⁻².
Trained on CDL-C only, both networks collapse on an unseen UMi channel; training on a mix of channels fixes this for the estimator (UMi: 5.9 → ≈ 2.4 dB).

Built with [NVIDIA Sionna](https://nvlabs.github.io/sionna/) 2.x (PyTorch backend). Simulations ran on a Google Colab T4 GPU.

![BLER of all methods on CDL-C at 0 m/s](figures/e1_all_bler.png)

## System

| Parameter | Value |
| --- | --- |
| Channel | 3GPP TR 38.901 CDL-C (training and E1/E2/E5), CDL-D and UMi (E3), delay spread 100 ns, carrier 3.5 GHz |
| Resource grid | 14 OFDM symbols × 76 subcarriers, 30 kHz spacing, Kronecker pilots on symbols 2 and 11 |
| Antennas | SIMO 1 × 2 (dual-polarized base station) |
| Modulation and coding | 16-QAM, 5G LDPC rate 1/2 (n = 3648, k = 1824 bits per slot) |
| Equalization | LMMSE equalizer, APP demapper, LDPC decoder |
| Monte Carlo | 100 block errors per point, or at most 1000 batches of 128 slots |

**Methods compared**

- **Perfect CSI** — the true channel is given to the equalizer (upper bound).
- **LS** — least-squares estimation on pilots, linear interpolation.
- **LMMSE** — LMMSE estimation with time, frequency and spatial covariances estimated on the *test* channel (a genie prior; see Limitations).
- **Neural estimator** — residual CNN (4 blocks, 64 channels, 300,676 parameters) that refines the LS estimate; trained with MSE against the true channel. The classical equalizer and demapper are kept.
- **Neural receiver** — CNN of the same size mapping the received grid and the noise level directly to LLRs; trained with binary cross-entropy on the coded bits.

## Results

Eb/N0 (dB) needed for BLER = 10⁻¹. Values marked ≈ are interpolated on a 0.5 dB grid.

**E1 — CDL-C, 0 m/s**

| Method | Eb/N0 at BLER = 10⁻¹ | Gap to perfect CSI |
| --- | --- | --- |
| Perfect CSI | 0.58 | — |
| LMMSE | 0.64 | +0.06 |
| Neural estimator | 1.38 | +0.80 |
| Neural receiver | 1.42 (error floor ~10⁻²) | +0.84 |
| LS | 3.79 | +3.21 |

**E2 — mobility (CDL-C, networks trained at 0 m/s only)**

| Method | 0 m/s | 10 m/s | 30 m/s |
| --- | --- | --- | --- |
| Perfect CSI | 0.58 | 0.57 | 0.58 |
| LMMSE | 0.64 | 0.63 | 0.97 |
| Neural estimator | 1.38 | 1.32 | 1.45 |
| Neural receiver | 1.42 | 1.59 | 2.78 |
| LS | 3.79 | 3.75 | 3.74 |

At 30 m/s and BLER = 10⁻³, the neural estimator needs 2.36 dB against 2.96 dB for LMMSE (confirmed on an independent run, seed 7, ≥ 100 errors per point).

![Required Eb/N0 vs. speed](figures/e2_mobility.png)

**E3 — generalization (networks trained on CDL-C only)**

| Method | CDL-D (LOS) | UMi |
| --- | --- | --- |
| Perfect CSI | 0.61 | 1.33 |
| LMMSE | 0.64 | 1.70 (floor ~10⁻³) |
| Neural estimator | 1.43 | 5.92 (floor ~5·10⁻²) |
| Neural receiver | 3.85 | not reached (BLER ≈ 0.6) |
| LS | 3.80 | 4.51 |

![Generalization to CDL-D and UMi](figures/e3_generalization.png)

**E3b — training on a mix of channels (CDL-C, CDL-D, UMi)**

| Model | Training | CDL-C | CDL-D | UMi |
| --- | --- | --- | --- | --- |
| Neural estimator | CDL-C only | 1.38 | 1.43 | 5.92 |
| Neural estimator | Mix | ≈ 1.3 | ≈ 1.36 | ≈ 2.4 |
| Neural receiver | CDL-C only | 1.42 | 3.85 | not reached |
| Neural receiver | Mix, one channel per batch | fails (BER ≈ 0.40) | ≈ 4.2 (floor ~3·10⁻²) | fails (BER ≈ 0.40) |
| Neural receiver | Mix, all channels in every batch | ≈ 2.5 (floor ~10⁻²) | ≈ 1.1 | not reached (BLER ≈ 0.5) |

The estimator's collapse on UMi was a distribution shift: trained on the mix, it loses nothing on CDL-C or CDL-D and needs about 2.1 dB less than LS on UMi.
With one channel per batch, the neural receiver learned only one channel (bimodal training rate). Putting all channels in every batch — the only change — made it learn CDL-C and CDL-D, but it still fails on UMi and costs about 1.1 dB on CDL-C against the specialized network.

**E4 — complexity (Tesla T4, unoptimized PyTorch)**

| Method | Parameters | Latency, batch 1 (ms) | Per slot, batch 128 (ms) |
| --- | --- | --- | --- |
| Perfect CSI | — | 2.43 | 0.071 |
| LS | — | 4.41 | 0.063 |
| LMMSE | — | 45.81 | 1.273 |
| Neural estimator | 300,676 | 5.54 | 0.309 |
| Neural receiver | 300,676 | 1.42 | 0.246 |

**E5 — ablation: depth of the neural estimator (CDL-C, 0 m/s)**

| Residual blocks | Parameters | Eb/N0 at BLER = 10⁻¹ |
| --- | --- | --- |
| 1 | 79,108 | 1.45 |
| 2 | 152,964 | 1.39 |
| 4 | 300,676 | 1.37 |
| 8 | 596,100 | 1.35 |

One block keeps 97 % of the gain over LS of the 4-block network: depth gives diminishing returns.

![E5 depth ablation](figures/e5_depth.png)

## Limitations

- **LMMSE is a genie baseline:** its covariances are estimated on the test channel, which a real receiver does not know. On UMi, its floor comes from covariance mismatch and an underestimated error variance.
- **No inter-carrier interference:** the channel is simulated in the frequency domain, so mobility only changes the channel over time. This is why perfect CSI does not depend on speed.
- **Neural receiver error floor** near 10⁻² on CDL-C; an LLR-scaling test (α from 0.4 to 1.5) did not remove it, so overconfident LLRs are not the cause.
- **One seed per training run;** values marked ≈ are interpolated on a 0.5 dB grid.
- **Timings** compare methods within this implementation only; they are not optimized latencies.

## Reproduce

```bash
pip install -r requirements.txt
# E1 baselines, then train and evaluate the two networks
python -m src.evaluate --config configs/e1_baselines.yaml
python -m src.train    --config configs/e1_neural_est.yaml
python -m src.evaluate --config configs/e1_neural_est.yaml
python -m src.train    --config configs/e1_neural_rx.yaml --ckpt ckpt/rx.pt
python -m src.evaluate --config configs/e1_neural_rx.yaml
# E2, E3, E3b: one method at a time, each result saved as soon as it ends
python -m src.run_methods --config configs/e3_umi.yaml --save-dir results/runs
# E4
python -m src.complexity --config configs/e4_complexity.yaml
```

Every experiment is one config file in `configs/` and one command. Raw results are written to `results/` as CSV; figures are drawn from those CSV files (`src/plots.py`, `src/summarize.py`, `src/plot_e3.py`, `src/plot_e5.py`), never by re-simulating. Seeds are fixed (42 by default).

## Repository layout

```
configs/    one YAML file per experiment
src/        system.py (link), models.py (CNNs), train.py, evaluate.py, run_methods.py, complexity.py, plotting scripts
results/    raw CSV results, training logs, covariances (cov/), trained weights (models/)
figures/    PNG (README) and PDF (report) figures
report/     4-page IEEE report
```
