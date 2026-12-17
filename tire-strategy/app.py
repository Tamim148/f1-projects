"""Step 6: compare pit strategies in the browser. Run with `uv run streamlit run app.py`."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import model
import pitstops
import simulator as sim
from data import DRY

COLORS = {"SOFT": "#257de0", "MEDIUM": "#f47230", "HARD": "#00b894"}

st.set_page_config(page_title="F1 pit strategy", layout="wide")


@st.cache_data
def prepare():
    """Everything the page needs. Only 2022-24 is used to learn; later seasons are predictions."""
    laps = data.load()
    stops = pitstops.stops(laps)
    past = stops["Season"].isin(data.TRAIN_SEASONS)
    cars = pitstops.safety_cars(laps)
    cars = cars[cars["Season"].isin(data.TRAIN_SEASONS)]
    had = (cars["Length"] > 0).groupby(cars["Circuit"]).agg(["sum", "size"])
    overall = float((cars["Length"] > 0).mean())
    # Two to three races per circuit is too few to trust alone, so blend with four average races.
    chance = (had["sum"] + 4 * overall) / (had["size"] + 4)
    return (model.WearModel().fit(model.split(laps)[0]), *pitstops.pit_loss(stops[past]), chance, overall,
            pitstops.field_plans(laps, stops).sort_values(["Season", "RaceId"], ascending=[False, True]))


@st.cache_data
def ranking(circuit: str, laps: int, loss: float):
    race = sim.Race.build(wear, circuit, laps, loss)
    return race, *sim.pace_ranking(race, sim.legal_plans(laps))


def best_per_tire_set(plans, times, n=8) -> pd.DataFrame:
    """The fastest timing for each set of tires; order is ignored because it does not change the time."""
    seen, rows = set(), []
    for p, t in zip(plans, times):
        key = tuple(sorted(p.compounds))
        if key not in seen:
            seen.add(key)
            rows.append({"Tires": " > ".join(c.title() for c in p.compounds), "Stops": len(p.pits),
                         "Pit laps": ", ".join(map(str, p.pits)), "Slower than best (s)": round(t - times[0], 1)})
    return pd.DataFrame(rows[:n])


def style(fig, x, y):
    fig.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12), xaxis_title=x, yaxis_title=y, font_color="#191919")
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(gridcolor="#e7e7e7", zerolinecolor="#c2c2c2")
    return fig


def plan_picker(name: str, default: sim.Plan, laps: int, key: str) -> sim.Plan | None:
    st.markdown(f"**Plan {name}**")
    stops = st.radio("Stops", (1, 2), index=len(default.pits) - 1, horizontal=True, key=f"{key}-n")
    tires, pits = [], []
    for i, col in enumerate(st.columns(stops + 1)):
        start = default.compounds[i] if i < len(default.compounds) else "HARD"
        tires.append(col.selectbox(f"Stint {i + 1}", DRY, DRY.index(start), format_func=str.title, key=f"{key}-{stops}-t{i}"))
    for i, col in enumerate(st.columns(stops)):
        start = default.pits[i] if len(default.pits) == stops else round(laps * (i + 1) / (stops + 1))
        pits.append(col.number_input(f"Stop {i + 1}: end of lap", 1, laps - 1, start,
                                     key=f"{key}-{stops}-p{i}"))
    if len(set(tires)) < 2:
        st.error("Use at least two different tires. That is the rule in a dry race.")
    elif stops == 2 and pits[0] >= pits[1]:
        st.error("The second stop must come after the first.")
    else:
        lengths = np.diff((0, *pits, laps))
        for c, n in zip(tires, lengths):
            if n > sim.MAX_AGE[c]:
                st.warning(f"{n} laps on {c.title()} is longer than almost any real stint ({sim.MAX_AGE[c]}), so this is a guess.")
        return sim.Plan(tuple(tires), tuple(int(p) for p in pits))
    return None


wear, losses, default_loss, sc_share, sc_chance, sc_overall, real = prepare()

st.title("F1 pit strategy simulator")
st.caption("Learns tire wear from 2022 to 2024 races, then finds the fastest plan for a car with a clear track. "
           "It does not model traffic, rain or rivals.")

race_id = st.selectbox("Race", real["RaceId"])
row = real.set_index("RaceId").loc[race_id]
circuit, laps = row["Circuit"], int(row["RaceLaps"])
left, right = st.columns(2)
loss = left.slider("Time lost per pit stop (s)", 10.0, 40.0, round(float(losses.get(circuit, default_loss)), 1), 0.5, key=f"loss-{race_id}")
chance = right.slider("Chance of a safety car", 0, 100, round(100 * float(sc_chance.get(circuit, sc_overall))), 5, format="%d%%", key=f"sc-{race_id}") / 100

if row["Season"] in data.TRAIN_SEASONS:
    st.info("The model learned from this race, so a match here is not a fair test. Pick 2025 or 2026 for real predictions.")
if circuit not in wear.circuits:
    st.info("No 2022 to 2024 race at this circuit, so average tire wear is used.")
if race_id in data.FORCED_STOPS:
    st.warning(f"Special rule at this race: {data.FORCED_STOPS[race_id]}. The simulator does not apply it.")

race, plans, times = ranking(circuit, laps, loss)
one, two, three = st.columns(3)
one.metric("Fastest plan", f"{len(plans[0].pits)} stop" + ("s" if len(plans[0].pits) > 1 else ""),
           " > ".join(c.title() for c in plans[0].compounds), delta_color="off", delta_arrow="off")
two.metric("Simulated pit laps", ", ".join(map(str, plans[0].pits)))
three.metric("What most teams did", ", ".join(f"{x:.0f}" for x in row["PitLaps"]),
             f"{row['Stops']} stop{'s' if row['Stops'] > 1 else ''}, {row['Agree']:.0%} of finishers", delta_color="off", delta_arrow="off")

st.subheader("Compare two plans")
other = next(p for p in plans if len(p.pits) != len(plans[0].pits))
a_col, b_col = st.columns(2)
with a_col:
    a = plan_picker("A", plans[0], laps, f"{race_id}-A")
with b_col:
    b = plan_picker("B", other, laps, f"{race_id}-B")

if a and b:
    cost, pits = sim.lap_costs(race, [a, b])
    total = np.cumsum(cost + pits * loss, axis=1)
    gap = total[1] - total[0]
    runs = sim.monte_carlo(race, [a, b], chance, sc_share)
    diff = runs[1] - runs[0]
    if np.allclose(diff, 0):
        st.markdown("**The two plans are equal on pace.**")
    else:
        leader, share = ("A", (diff > 0).mean()) if (diff > 0).mean() >= 0.5 else ("B", (diff < 0).mean())
        low, high = np.percentile(diff, [5, 95])
        st.markdown(f"**Plan {leader} is faster in {share:.0%} of 2,000 simulated races.** "
                    f"B minus A is usually between {low:+.1f}s and {high:+.1f}s.")
    fig = go.Figure(go.Scatter(x=np.arange(1, laps + 1), y=gap, line=dict(color="#257de0", width=2),
                               hovertemplate="%{y:+.1f}s<extra></extra>"))
    st.plotly_chart(style(fig, "Lap", "Plan B behind plan A (s)"), width="stretch")
    st.caption("Above zero, A is ahead. Jumps are pit stops. No safety car in this chart. The percentage above only "
               "covers safety car luck, not mistakes in the wear estimate, so the real odds are closer to even.")

wear_col, table_col = st.columns(2)
with wear_col:
    st.subheader("Tire wear at this circuit")
    fig = go.Figure()
    for c in DRY:
        age = np.arange(1, min(sim.MAX_AGE[c], laps) + 1)
        fig.add_scatter(x=age, y=race.cost[c][:len(age)], name=c.title(), line=dict(color=COLORS[c], width=2),
                        hovertemplate="%{y:.2f}s")
    st.plotly_chart(style(fig, "Tire age (laps)", "Slower than a new medium (s per lap)"), width="stretch")
with table_col:
    st.subheader("Fastest plans")
    st.dataframe(best_per_tire_set(plans, times), hide_index=True, width="stretch")
    st.caption("Plans within a few seconds of each other are too close for this model to separate. "
               "Reversing the tire order gives the same time.")
