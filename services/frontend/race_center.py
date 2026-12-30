"""Streamlit bridge for an animated, recorded-data race broadcast workspace."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from services.frontend.battery_context import BatteryAssumptions, BatteryRaceContext
from services.live.race_data import (
    RaceFeed,
    RaceFeedError,
    load_live,
    load_replay,
    load_telemetry,
    session_catalog,
    timestamp,
)
from services.simulator.circuits import LOCATION_REFERENCE
from services.simulator.pit_time import load_pit_time_model, predict_pit_time

_component = components.declare_component(
    "pitwall_race_center", path=str(Path(__file__).parent / "race_center_component")
)


@st.cache_resource
def _feed() -> RaceFeed:
    return RaceFeed()


@st.cache_data(show_spinner=False)
def _replay(meta: dict[str, Any]) -> dict[str, Any]:
    return load_replay(_feed(), meta)


@st.cache_data(show_spinner=False)
def _telemetry(key: int, driver: int, origin: str, duration: float) -> list[list[Any]]:
    return load_telemetry(_feed(), key, driver, origin, duration)


def _battery_scenario(values: Any, contexts: dict[str, Any]) -> dict[str, Any]:
    """Preview the remaining distance from explicit energy assumptions."""
    request = BatteryAssumptions.model_validate(values)
    if request.target not in contexts:
        raise ValueError("Race context is unavailable")
    context_data = dict(contexts[request.target])
    context_data["completed_laps"] = request.completed_laps if request.target == "current" else 0
    context_data["last_status"] = request.last_status if request.target == "current" else 0
    context = BatteryRaceContext.model_validate(context_data)
    inputs = request.model_dump(include={"recovery", "pace", "tyre", "charge"})
    # Keep model imports out of Race Center until the user asks for a simulation.
    from services.frontend.battery_lab import DEFAULT_RUN, load_policy, simulate
    from services.simulator.energy_profile_env import EnergyProfile

    model, options = load_policy(
        Path(os.environ.get("PITWALL_BATTERY_RUN", str(DEFAULT_RUN))),
        expected_gate_version="race-v3",
    )
    profile = EnergyProfile(
        initial_mj=inputs["charge"],
        recovery_mj=inputs["recovery"],
        pace_s_per_mj=inputs["pace"],
        excess_tyre_s_per_mj=inputs["tyre"],
    )
    pit = context.relative_pit_lap(request.pit_lap)
    candidate = simulate(
        profile, context.remaining_laps, pit, 0, model, options, initial_status=context.last_status
    )
    balanced = simulate(
        profile, context.remaining_laps, pit, 0, None, initial_status=context.last_status
    )
    return {
        "settings": inputs,
        "context": {**context.model_dump(), "target": request.target, "pit_lap": request.pit_lap},
        "remaining_laps": context.remaining_laps,
        "policy_version": "race-v3",
        "experimental": True,
        "outside_recovery_training_range": not 1.2 <= request.recovery <= 3.6,
        "start_mode": str(candidate.Mode.iloc[0]),
        "final_charge_mj": float(candidate["Charge (MJ)"].iloc[-1]),
        "conserve_laps": int(candidate.Mode.eq("Conserve").sum()),
        "push_laps": int(candidate.Mode.eq("Push").sum()),
        "delta_s": float(
            candidate["Battery effect (s)"].sum() - balanced["Battery effect (s)"].sum()
        ),
    }


def _prepared_race() -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Expose a checked pre-race snapshot without downloading future race data."""
    from services.live.race_preparation import load_preparation

    root = Path(os.environ.get("PITWALL_NEXT_RACE", "runs/next-race"))
    try:
        prepared = load_preparation(root)
        if prepared.race_laps is None:
            return None, {}
        label = "Abu Dhabi" if prepared.circuit_reference_round == 24 else prepared.target.location
        context = BatteryRaceContext(
            session_key=prepared.target.session_key,
            label=f"{label} · pre-race",
            total_laps=prepared.race_laps,
            distance_source=str(prepared.distance_source),
        )
        summary = {
            "label": label,
            "date_start": prepared.target.date_start.isoformat(),
            "race_laps": prepared.race_laps,
            "as_of": prepared.as_of_utc.isoformat(),
            "sessions": len(prepared.completed_sessions),
            "policy_status": "Experimental candidate; battery inputs are assumptions",
            "is_upcoming": timestamp(prepared.target.date_start)
            > timestamp(datetime.now().astimezone()),
        }
        return summary, {"next": context.model_dump()}
    except (OSError, ValueError, KeyError, TypeError):
        return None, {}


def _handle(event: Any) -> None:
    if not isinstance(event, dict) or st.session_state.get("rc_event") == event.get("nonce"):
        return
    st.session_state.rc_event = event.get("nonce")
    action, value = event.get("action"), event.get("value", "")
    if action == "driver":
        st.session_state.rc_driver = int(value)
    elif action == "session":
        st.session_state.rc_session = int(value)
    elif action == "year":
        st.session_state.rc_year = int(value)
        st.session_state.pop("rc_session", None)
    elif action == "mode" and value in ("replay", "live"):
        st.session_state.rc_mode = value
    elif action == "lab":
        st.session_state.workspace = "lab"
    elif action == "battery-simulate":
        try:
            st.session_state.rc_battery_result = _battery_scenario(
                value, st.session_state.get("rc_battery_contexts", {})
            )
        except (ImportError, OSError, ValueError, KeyError, RuntimeError, TypeError):
            st.session_state.rc_battery_result = {
                "error": (
                    "Battery simulation unavailable. Check the assumptions and trained checkpoint."
                )
            }
    else:
        return
    st.rerun()


def render_race_center() -> None:
    """Render a single client-side timeline; Python only reloads on data changes."""
    st.markdown(
        """<style>
        [data-testid="stHeader"], [data-testid="stSidebar"], #MainMenu, footer {display:none}
        .block-container {max-width:none; padding:0.7rem 1rem 0!important}
        [data-testid="stAppViewContainer"] {background:#0a0c10}
        [data-testid="stElementContainer"]:has(iframe) {line-height:0}
        </style>""",
        unsafe_allow_html=True,
    )
    feed = _feed()
    year = int(st.session_state.get("rc_year", datetime.now().year))
    driver = int(st.session_state.get("rc_driver", 1))
    mode = st.session_state.get("rc_mode", "replay")
    archive_error = None
    try:
        catalog = session_catalog(feed, year)
    except RaceFeedError as error:
        catalog = []
        archive_error = str(error)
    meta = next(
        (item for item in catalog if item["session_key"] == st.session_state.get("rc_session")),
        next(
            (item for item in catalog if item["circuit_short_name"] == "Monza"),
            catalog[-1] if catalog else None,
        ),
    )
    base: dict[str, Any] = {
        "year": year,
        "years": list(range(datetime.now().year, 2022, -1)),
        "catalog": catalog,
        "mode": mode,
        "driver": driver,
        "battery_result": st.session_state.get("rc_battery_result"),
    }
    base["next_race"], prepared_contexts = _prepared_race()

    def pit_estimate(race_meta: dict[str, Any]) -> dict[str, Any] | None:
        """Serve only past-race model statistics; current stops are blended in the UI."""
        try:
            model = load_pit_time_model()
            venue = LOCATION_REFERENCE.get(str(race_meta.get("circuit_short_name", "")), 0)
            return predict_pit_time(model, venue)
        except (OSError, ValueError, KeyError):
            return None

    @st.fragment(run_every="15s" if mode == "live" else None)
    def screen() -> None:
        payload = dict(base)
        try:
            if archive_error and mode == "replay":
                payload["notice"] = {
                    "title": "Race archive unavailable.",
                    "detail": archive_error,
                }
            elif mode == "live":
                sessions = feed.get("sessions", {"session_key": "latest"}, ttl=15)
                active = next(
                    (
                        item
                        for item in sessions
                        if timestamp(item["date_start"])
                        <= timestamp(datetime.now().astimezone())
                        <= timestamp(item["date_end"])
                    ),
                    None,
                )
                if active is None:
                    payload["notice"] = {
                        "title": "The paddock is quiet.",
                        "detail": (
                            "There is no active session in the OpenF1 feed. Choose a recorded race "
                            "to watch the timing tower and cars in motion."
                        ),
                    }
                elif not feed.authenticated:
                    payload["notice"] = {
                        "title": "Live feed needs a connection.",
                        "detail": (
                            "OpenF1 requires a subscription for real-time data. Configure "
                            "OPENF1_TOKEN or account credentials on the server, then restart. "
                            "Recorded races are ready to watch."
                        ),
                    }
                else:
                    payload["race"], payload["telemetry"], payload["freshness"] = load_live(
                        feed, active, driver
                    )
                    payload["pit_time"] = pit_estimate(active)
            elif meta:
                with st.spinner(
                    "Preparing recorded positions and timing… First load caches the race locally."
                ):
                    payload["race"] = _replay(meta)
                    payload["pit_time"] = pit_estimate(meta)
                    payload["telemetry"] = _telemetry(
                        int(meta["session_key"]),
                        driver,
                        payload["race"]["origin"],
                        payload["race"]["duration"],
                    )
            else:
                payload["notice"] = {
                    "title": "No completed races yet.",
                    "detail": "Choose another season to explore the archive.",
                }
        except (RaceFeedError, ValueError, OSError) as error:
            payload["notice"] = {
                "title": "The feed is taking a pit stop.",
                "detail": f"{error}. Switch to a recorded race or retry the connection.",
            }
        contexts = dict(prepared_contexts)
        race = payload.get("race")
        if race:
            expected = prepared_contexts.get("next", {})
            total = (
                expected.get("total_laps")
                if expected.get("session_key") == race["id"]
                else (race["total_laps"] if mode == "replay" else None)
            )
            if total:
                contexts["current"] = BatteryRaceContext(
                    session_key=int(race["id"]),
                    label=f"{race['meta'].get('location', 'Selected race')} · #{driver}",
                    driver_number=driver,
                    total_laps=int(total),
                    distance_source=str(expected.get("distance_source"))
                    if expected.get("session_key") == race["id"]
                    else "Recorded session distance",
                ).model_dump()
        payload["battery_contexts"] = contexts
        st.session_state.rc_battery_contexts = contexts
        event = _component(payload=payload, key="race_center", default=None)
        _handle(event)

    screen()
