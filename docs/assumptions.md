# Modelling Assumptions

This document records every explicit modelling assumption in the Self-Optimizing Wireless Sensor Network (WSN) simulator.

## 1. Channel & Physical Layer
1. **Frequency & Radio Preset:** Models an IEEE 802.15.4-like 2.4 GHz low-power wireless sensor radio (250 kbps nominal bitrate, 0 dBm default TX power, -100 dBm thermal noise floor, $d_0 = 1\text{ m}$ reference distance, $PL(d_0) = 40.0\text{ dB}$).
2. **Log-Distance Path Loss & Directional Shadowing:** Path loss follows $PL(d) = PL(d_0) + 10 n \log_{10}(\max(d, d_0)/d_0)$. Log-normal shadowing $X_\sigma^{(u \to v)} \sim \mathcal{N}(0, \sigma^2)$ is drawn per ordered pair $(u, v)$ so forward and reverse links are asymmetric ($X_\sigma^{(u \to v)} \neq X_\sigma^{(v \to u)}$). When nodes move slowly, shadowing is re-evaluated or perturbed smoothly, while static nodes keep fixed directional shadowing.
3. **Time-Varying Fading:** Small-scale fading $F_{u \to v}(t)$ in dB is modelled as a stationary AR(1) Gauss-Markov process:
   $F(t) = \rho F(t-\Delta t) + \sqrt{1 - \rho^2}\,\sigma_f Z$, where $Z \sim \mathcal{N}(0,1)$ and $\Delta t$ is the elapsed time since last channel evaluation (with $\rho = \rho_0^{\Delta t}$ for time-consistent decorrelation).
4. **Gilbert-Elliott Burst Loss:** Each ordered link $(u, v)$ maintains an independent 2-state Markov chain $\{G, B\}$ with transition probabilities $p_{G \to B}$ and $p_{B \to G}$ stepped per packet attempt. In state $G$, no burst erasure occurs; in state $B$, packets suffer an additional burst loss probability $p_{\text{bad\_loss}}$ (equivalently, survival probability $1 - p_{\text{bad\_loss}}$).
5. **Interference:** Total interference power at receiver $v$ is the linear sum (in mW) of concurrent overlapping transmissions on the channel plus any injected external interference burst events active at time $t$ within the burst radius.
6. **SNR to Packet Reception:** Instantaneous SNR (linear) is $\gamma = P_{\text{rx,mW}} / (N_{0,\text{mW}} + I_{\text{mW}})$. Bit error rate uses the coherent BPSK/O-QPSK approximation $\text{BER}(\gamma) = \frac{1}{2}\operatorname{erfc}(\sqrt{\max(\gamma, 0)})$. Packet reception probability for $L$ bits is $P_{\text{pkt}} = (1 - \text{BER}(\gamma))^L \cdot p_{\text{GE}}(s)$.

## 2. Energy Model
1. **First-Order Radio Model (Heinzelman et al.):**
   - Transmit energy for $k$ bits over distance $d$:
     $E_{\text{tx}}(k, d) = k E_{\text{elec}} + k \epsilon_{\text{fs}} d^2$ if $d < d_{\text{crossover}}$, else $k E_{\text{elec}} + k \epsilon_{\text{mp}} d^4$, where $d_{\text{crossover}} = \sqrt{\epsilon_{\text{fs}} / \epsilon_{\text{mp}}}$.
   - Receive, overhearing, and control-packet reception energy: $E_{\text{rx}}(k) = k E_{\text{elec}}$.
   - Idle listening and sleep energy: $E_{\text{idle}}(\Delta t) = P_{\text{idle}}\Delta t$, $E_{\text{sleep}}(\Delta t) = P_{\text{sleep}}\Delta t$.
2. **Node Death:** A node dies immediately when `residual_energy_j <= 0.0`. Dead nodes cannot transmit, receive, overhear, or relay; queued packets at a dead node are dropped.

## 3. MAC Layer
1. **Simplified CSMA/CA:** Before transmitting, a node senses the channel; if busy, it performs binary exponential backoff up to `max_cca_backoffs` before dropping or retrying.
2. **Collisions & Capture:** If two or more transmissions overlap at receiver $v$, their received powers sum into $I_{\text{other}}$; reception succeeds only if SNR still yields a successful draw (supporting capture effect naturally via SNR).
3. **ACKs & Retries:** Data packets (unicast) wait for a link-layer ACK. If no ACK arrives within `ack_timeout_s`, the sender retries up to `max_retries` times. Broadcast beacons and cooperative relay transmissions follow configured ACK rules (relay transmissions are overheard by source/other relays).
4. **Overhearing:** Any awake node within radio range that is not currently transmitting attempts to decode overheard data/ACK packets, paying `consume_rx(bits)` energy.

## 4. Link Estimator & Neighbor Discovery
1. **Strict Information Isolation:** Protocol code (`LinkEstimator`, `NeighborDiscovery`, `RoutingStrategy`, `SelfOptimizer`) never accesses `ChannelModel` or true link parameters. It only observes `rssi_dbm`, `snr_db`, and packet/ACK reception events delivered by `MACLayer`.
2. **EWMA & ETX:** RSSI, SNR, and windowed PRR are smoothed with EWMA. ETX is $\text{ETX} = 1 / \max(\text{PRR}_{u\to v}\cdot\text{PRR}_{v\to u}, \text{PRR}_{\min})$.
3. **Confidence & Staleness:** Confidence grows asymptotically with observation count and decays exponentially with staleness $(t - t_{\text{last}})$.
4. **Trickle-like Beacons:** Beacon intervals double when topology/link estimates are stable and reset to $I_{\min}$ upon detecting neighbor changes or significant link quality shifts.

## 5. Cooperative Routing & Self-Optimization
1. **Loop Prevention:** Every data packet carries a `(source_id, seq_num)` pair for duplicate suppression, and nodes only forward/relay toward neighbors with strictly smaller routing gradient (`grad(v) < grad(u)`).
2. **Selective Decode-and-Forward:** Candidate relays only schedule a priority backoff if they successfully decode the data packet, have positive progress to the sink, and do not overhear an ACK from the intended next-hop before their backoff expires.
3. **Hysteresis & Hold Time:** Route/relay switches require a minimum score margin $\delta_{\text{hyst}}$ and minimum hold time $T_{\text{hold}}$ to prevent route flapping.
4. **Self-Optimization:**
   - Rule-based controller periodically adjusts scoring weights and cooperation threshold from recent windowed PDR and residual energy coefficient of variation.
   - Contextual bandit (LinUCB) is implemented as a separate, non-deep-learning option for relay selection.
