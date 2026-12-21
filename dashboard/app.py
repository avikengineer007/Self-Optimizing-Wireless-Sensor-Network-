"""Streamlit live dashboard for WSN topology, active relay paths, metrics, and fault injection."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from wsn.channel import InterferenceBurst
from wsn.config import load_config
from wsn.simulator import Simulator


st.set_page_config(page_title="Self-Optimizing WSN Dashboard", layout="wide")
st.title("Self-Optimizing Cooperative WSN Dashboard")

with st.sidebar:
    st.header("Simulation Controls")
    strategy = st.selectbox(
        "Routing Strategy",
        ["cooperative", "etx", "min_hop", "random_relay", "direct"],
        index=0,
    )
    opt_mode = st.selectbox("Self-Optimization", ["rule_based", "bandit", "none"], index=0)
    num_nodes = st.slider("Number of Sensor Nodes", min_value=10, max_value=100, value=25, step=5)
    seed = st.number_input("Seed", min_value=1, max_value=99999, value=42, step=1)
    step_s = st.slider("Step Duration (s)", min_value=5.0, max_value=60.0, value=15.0, step=5.0)
    mobility = st.slider("Mobility Speed (m/s)", min_value=0.0, max_value=2.0, value=0.0, step=0.2)

    col_init, col_step = st.columns(2)
    init_clicked = col_init.button("Initialize / Reset", use_container_width=True)
    step_clicked = col_step.button("Run / Step", use_container_width=True)

if "sim" not in st.session_state or init_clicked:
    cfg = load_config(
        "configs/default.yaml",
        overrides={
            "seed": int(seed),
            "num_nodes": int(num_nodes),
            "area_width_m": 150.0,
            "area_height_m": 150.0,
            "sink_pos": [75.0, 75.0],
            "mobility_speed_mps": float(mobility),
            "routing": {"strategy": strategy},
            "optimization": {"mode": opt_mode},
        },
    )
    sim = Simulator(cfg)
    sim.start()
    st.session_state.sim = sim
    st.session_state.target_t = 0.0

sim: Simulator = st.session_state.sim

with st.sidebar:
    st.divider()
    st.subheader("Live Fault & Interference Injection")
    alive_ids = [nid for nid, n in sim.nodes.items() if nid != 0 and n.is_alive]
    if alive_ids:
        kill_id = st.selectbox("Node to Kill", alive_ids)
        if st.button("Kill Selected Node", use_container_width=True):
            sim.nodes[int(kill_id)].kill()
            st.warning(f"Killed node {kill_id} at t={sim.env.now:.1f}s")

    if st.button("Inject Interference Burst (Center, 15s)", use_container_width=True):
        now = sim.env.now
        sim.channel.add_interference_burst(
            InterferenceBurst(
                start_s=now,
                end_s=now + 15.0,
                x=sim.cfg.sink_pos[0],
                y=sim.cfg.sink_pos[1],
                radius_m=55.0,
                power_dbm=-75.0,
            )
        )
        st.warning(f"Injected interference burst [{now:.1f}s, {now+15.0:.1f}s]")

if step_clicked:
    st.session_state.target_t += float(step_s)
    sim.env.run(until=st.session_state.target_t)

metrics = sim.collect_metrics(max(sim.env.now, 1.0))

# Top metric cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sim Time", f"{sim.env.now:.1f} s")
c2.metric("PDR", f"{metrics.pdr * 100:.1f}%")
c3.metric("Median Delay", f"{metrics.delay_median_s * 1000:.2f} ms" if not np.isnan(metrics.delay_median_s) else "N/A")
c4.metric("Energy / Pkt", f"{metrics.energy_per_delivered_j * 1000:.3f} mJ" if np.isfinite(metrics.energy_per_delivered_j) else "N/A")
c5.metric("Alive Nodes", f"{metrics.alive_nodes_end} / {sim.cfg.num_nodes}")

col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    st.subheader("Live Topology & Active Relay Paths")
    fig, ax = plt.subplots(figsize=(7, 6))
    now = sim.env.now

    # Draw estimated links colored by PRR
    for u, node in sim.nodes.items():
        if not node.is_alive:
            continue
        x1, y1 = sim.positions[u]
        ests = node.estimator.get_all_estimates(now)
        for v, est in ests.items():
            if v in sim.nodes and sim.nodes[v].is_alive:
                x2, y2 = sim.positions[v]
                color = plt.cm.RdYlGn(est.prr_forward)
                ax.plot([x1, x2], [y1, y2], color=color, alpha=0.25, linewidth=1.0)

        # Highlight active next-hop / relay path
        if node.last_next_hop is not None and node.last_next_hop in sim.positions:
            nx, ny = sim.positions[node.last_next_hop]
            lw = 2.2 if node.last_used_relay else 1.4
            col = "dodgerblue" if node.last_used_relay else "dimgray"
            ax.annotate(
                "",
                xy=(nx, ny),
                xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=col, lw=lw, alpha=0.75),
            )

    # Draw nodes colored by residual energy
    for nid, node in sim.nodes.items():
        x, y = sim.positions[nid]
        if nid == 0:
            ax.scatter([x], [y], c="gold", edgecolors="black", s=180, marker="*", zorder=5, label="Sink")
        elif not node.is_alive:
            ax.scatter([x], [y], c="black", marker="x", s=70, zorder=4)
        else:
            ax.scatter([x], [y], c=[node.energy.energy_ratio], cmap="RdYlGn", vmin=0.0, vmax=1.0, edgecolors="black", s=75, zorder=4)
        ax.text(x + 1.5, y + 1.5, str(nid), fontsize=7)

    ax.set_xlim(0, sim.cfg.area_width_m)
    ax.set_ylim(0, sim.cfg.area_height_m)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Node Color = Residual Energy | Link Color = Est. PRR | Blue Arrow = Relay")
    st.pyplot(fig)
    plt.close(fig)

with col_right:
    st.subheader("Residual Energy & Overhead")
    sensors = [n for nid, n in sim.nodes.items() if nid != 0]
    fig2, ax2 = plt.subplots(figsize=(5, 3))
    ax2.bar([n.node_id for n in sensors], [n.energy.energy_ratio * 100 for n in sensors], color="seagreen")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Node ID")
    ax2.set_ylabel("Residual Energy (%)")
    ax2.set_title(f"Energy Variance: {metrics.residual_energy_variance:.4f}")
    st.pyplot(fig2)
    plt.close(fig2)

    st.write(
        {
            "packets_generated": metrics.packets_generated,
            "packets_delivered": metrics.packets_delivered,
            "delay_p95_s": round(metrics.delay_p95_s, 5) if not np.isnan(metrics.delay_p95_s) else None,
            "control_overhead_ratio": round(metrics.control_overhead_ratio, 4),
            "route_changes_per_hour": round(metrics.route_changes_per_hour, 2),
        }
    )
