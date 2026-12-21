# Self-Optimizing Cooperative Wireless Sensor Network (WSN)

Discrete-event SimPy simulator and interactive Streamlit dashboard for a self-optimizing wireless sensor network using signal-quality-based selective decode-and-forward node cooperation.

## Architecture

- **`src/wsn/channel.py`**: Log-distance path loss, directional log-normal shadowing (asymmetric links), AR(1) time-varying fading, per-link Gilbert-Elliott burst loss, external interference bursts, and O-QPSK BER-to-PER packet reception. Strictly simulator-internal.
- **`src/wsn/energy.py`**: First-order radio energy model (Heinzelman et al.) covering data/control TX ($d^2 / d^4$), RX, overhearing, idle listening, and sleep. Nodes die immediately at `residual_j <= 0`.
- **`src/wsn/mac.py`**: Simplified CSMA/CA with CCA, binary exponential backoff, bounded queues, link-layer ACKs, retry limits, concurrent interference/capture, and overhearing.
- **`src/wsn/link_estimator.py`**: Node-local link estimator using only local RSSI, SNR, and packet/ACK outcomes (EWMA, windowed PRR, ETX, confidence, staleness). Never reads true channel state.
- **`src/wsn/neighbor.py`**: Trickle-like adaptive beacon scheduler and routing gradient maintenance (hop count or ETX).
- **`src/wsn/routing/baselines.py`**: `DirectRouting`, `MinHopRouting`, `ETXRouting`, `RandomRelayRouting`.
- **`src/wsn/routing/cooperative.py`**: Selective decode-and-forward cooperative routing with multi-criteria scoring (both-hop link quality, residual energy, queue load, sink progress), cooperation trigger (PRR threshold or expected energy/pkt), priority-based relay backoff timers, hysteresis, minimum hold time, and sequence-number + gradient loop prevention.
- **`src/wsn/optimization/rule_based.py`**: Windowed rule-based controller adapting scoring weights and cooperation threshold from recent PDR and residual energy CV.
- **`src/wsn/optimization/bandit.py`**: Shared-parameter LinUCB contextual bandit for next-hop/relay selection (no deep learning).
- **`dashboard/app.py`**: Streamlit live topology viewer (node color = energy, link color = estimated PRR, blue arrows = cooperative relays), metric plots, and live node-kill / interference-burst injection.

## Design Decisions & Limitations

1. **Strict Protocol Isolation**: `LinkEstimator` and `RoutingStrategy` only receive `rssi_dbm`, `snr_db`, and ACK/RX events from `MACLayer`, never `ChannelModel`.
2. **Capture-Aware Collisions**: Overlapping transmissions sum linearly in mW at the receiver, so collisions degrade SNR rather than using a binary collision disc.
3. **Limitations**:
   - Single-channel half-duplex model without duty-cycled sleep scheduling (nodes remain awake in idle listening between transmissions).
   - Cooperative relay backoff uses a fixed SIFS+ACK guard window (`0.85 ms`); under heavy MAC contention, delayed ACKs can occasionally trigger redundant relay transmissions.
   - `DirectRouting` and single-hop baselines may outperform multi-hop/cooperative routing in small, dense, high-SNR topologies where direct links already have near-100% PRR, because relaying adds overhearing and second-hop energy overhead.

See [docs/assumptions.md](docs/assumptions.md) for the complete list of modelling assumptions.

## Reproduction Commands

### 1. Run Unit & Integration Tests
```powershell
pytest -v
```

### 2. Run 30-Seed Evaluation Suite & Generate Plots
Evaluation seeds (`1000..1029`) are strictly disjoint from tuning seeds (`configs/tuning.yaml`).
```powershell
$env:PYTHONPATH="src;."
python experiments/run_experiments.py --seeds 30 --start-seed 1000 --duration 60.0 --workers 6
python experiments/plot_results.py
```
Outputs are written to `results/raw_runs.csv`, `results/summary.csv`, and `results/plots/*.png`.

### 3. Launch Interactive Dashboard
```powershell
$env:PYTHONPATH="src;."
streamlit run dashboard/app.py
```
