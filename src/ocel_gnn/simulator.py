"""
simulator.py — Standalone BPMN-to-OCEL 2.0 discrete-event simulator.

Generates realistic Object-Centric Event Logs (OCEL 2.0 JSON) directly from a
declarative process specification (``configs/hm_onboarding.yaml``) or a parsed
BPMN 2.0 XML file — overcoming data scarcity when historical logs are absent.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

BPMN_NS = {"bpmn": "http://www.omg.org/spec/BPMN/20100524/MODEL"}


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_process_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Process config not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_bpmn_xml(bpmn_path: str | Path) -> Dict[str, Any]:
    """
    Lightweight stdlib BPMN 2.0 XML parser extracting tasks, gateways,
    sequence flows, and data object references without external C extensions.
    """
    tree = ET.parse(str(bpmn_path))
    root = tree.getroot()
    process = root.find(".//bpmn:process", BPMN_NS)
    if process is None:
        raise ValueError(f"No <bpmn:process> element found in {bpmn_path}")

    task_tags = {
        "task",
        "userTask",
        "serviceTask",
        "manualTask",
        "scriptTask",
        "sendTask",
        "receiveTask",
        "businessRuleTask",
    }
    gateway_tags = {"exclusiveGateway", "parallelGateway", "inclusiveGateway"}

    activities: List[Dict[str, str]] = []
    gateways: List[Dict[str, str]] = []
    data_objects: List[Dict[str, str]] = []
    sequence_flows: List[Dict[str, str]] = []

    for elem in process:
        local_tag = elem.tag.split("}")[-1]
        elem_id = elem.attrib.get("id", "")
        elem_name = (elem.attrib.get("name") or elem_id).strip()

        if local_tag in task_tags:
            activities.append({"id": elem_id, "name": elem_name, "bpmn_type": local_tag.lower()})
        elif local_tag in gateway_tags:
            gateways.append({"id": elem_id, "name": elem_name, "bpmn_type": local_tag.lower()})
        elif local_tag == "dataObjectReference":
            data_objects.append({"id": elem_id, "name": elem_name})
        elif local_tag == "sequenceFlow":
            sequence_flows.append(
                {
                    "id": elem_id,
                    "source": elem.attrib.get("sourceRef", ""),
                    "target": elem.attrib.get("targetRef", ""),
                }
            )

    return {
        "process_id": process.attrib.get("id", "unknown_process"),
        "activities": activities,
        "gateways": gateways,
        "data_objects": data_objects,
        "sequence_flows": sequence_flows,
    }


def _sample_duration_minutes(act_cfg: Dict[str, Any], rng: np.random.Generator) -> float:
    low = float(act_cfg.get("min_minutes", 60.0))
    high = float(act_cfg.get("max_minutes", low))
    dist = act_cfg.get("distribution", "fixed")

    if dist == "fixed" or high <= low:
        return low
    if dist == "normal":
        mean = 0.5 * (low + high)
        std = max((high - low) / 2.0, 1e-3)
        val = float(rng.normal(mean, std))
        return float(np.clip(val, max(1.0, low * 0.5), high * 1.5))
    return float(rng.uniform(low, high))


def _choose_xor_target(paths: List[Dict[str, Any]], rng: np.random.Generator) -> str:
    probs = np.array([float(p["probability"]) for p in paths], dtype=float)
    probs = probs / probs.sum()
    idx = int(rng.choice(len(paths), p=probs))
    return str(paths[idx]["target"])


def simulate_ocel_log(
    config: Dict[str, Any],
    *,
    variant: str = "as_is",
    num_cases: int = 1000,
    seed: int = 42,
    start_date: datetime = datetime(2024, 7, 1, 8, 0),
    max_steps_per_case: int = 80,
) -> Dict[str, Any]:
    """
    Simulate ``num_cases`` process executions of the configured BPMN model and
    emit an OCEL 2.0-compatible JSON structure containing:
      - ``ocel:global-event`` / ``ocel:global-object`` / ``ocel:global-log``
      - ``ocel:events`` with activity, timestamp, ``ocel:omap`` (with qualifiers),
        and ``ocel:vmap`` (case_id, step_attr, duration, cost, resource, gateway)
      - ``ocel:objects`` with ``ocel:type`` and ``ocel:ovmap``
    """
    rng = np.random.default_rng(seed)
    variants = config["variants"]
    if variant not in variants:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {list(variants.keys())}.")

    var_cfg = variants[variant]
    transitions: Dict[str, Any] = var_cfg["transitions"]
    parallel_gateways: Dict[str, Any] = var_cfg.get("parallel_gateways", {})
    activities_cfg: Dict[str, Any] = config["activities"]
    gateways_cfg: Dict[str, Any] = config["gateways"]
    object_types_cfg: Dict[str, Any] = config["object_types"]
    hourly_costs: Dict[str, float] = config["resource_hourly_costs_eur"]
    start_node: str = config["start_node"]
    end_node: str = config["end_node"]

    ocel_events: Dict[str, Any] = {}
    ocel_objects: Dict[str, Any] = {}
    event_counter = 0

    for case_idx in range(1, num_cases + 1):
        case_id = f"SimCase_{case_idx}"
        # Stagger case arrivals across the year within working hours (08:00–17:00)
        arrival_offset_days = int(rng.integers(0, 365))
        arrival_hour = int(rng.integers(8, 17))
        arrival_min = int(rng.integers(0, 60))
        current_ts = start_date + timedelta(
            days=arrival_offset_days, hours=arrival_hour - 8, minutes=arrival_min
        )

        # Lazily create per-case object instances as activities touch them
        case_object_ids: Dict[str, str] = {}

        def get_or_create_obj(
            obj_bpmn_id: str,
            ts: datetime,
            _case_idx: int = case_idx,
            _case_object_ids: Dict[str, str] = case_object_ids,
        ) -> str:
            if obj_bpmn_id not in _case_object_ids:
                meta = object_types_cfg[obj_bpmn_id]
                obj_type = meta["name"]
                oid = f"{obj_type.lower()}_c{_case_idx:04d}"
                _case_object_ids[obj_bpmn_id] = oid
                ocel_objects[oid] = {
                    "ocel:type": obj_type,
                    "ocel:ovmap": {
                        "name_attr": obj_type,
                        "status_attr": meta.get("initial_status", "created"),
                        "created_at": ts.isoformat(),
                    },
                }
            return _case_object_ids[obj_bpmn_id]

        def record_activity(
            act_id: str,
            step_num: int,
            ts_start: datetime,
            gw_id: Optional[str] = None,
            chosen_target: Optional[str] = None,
            _case_id: str = case_id,
        ) -> datetime:
            nonlocal event_counter
            act_cfg = activities_cfg[act_id]
            dur_min = _sample_duration_minutes(act_cfg, rng)
            ts_end = ts_start + timedelta(minutes=dur_min)

            res_pool = act_cfg.get("resources", ["DefaultResource"])
            resource = str(res_pool[int(rng.integers(0, len(res_pool)))])
            cost_eur = round((dur_min / 60.0) * float(hourly_costs.get(resource, 20.0)), 2)

            omap: List[str] = []
            qualifiers: Dict[str, str] = {}
            for obj_rel in act_cfg.get("objects", []):
                oid = get_or_create_obj(obj_rel["id"], ts_end)
                omap.append(oid)
                qualifiers[oid] = obj_rel.get("qualifier", "relates_to")

            event_id = f"sim_event_{event_counter:06d}"
            event_counter += 1
            ocel_events[event_id] = {
                "ocel:activity": act_cfg["name"],
                "ocel:timestamp": ts_end.isoformat(),
                "ocel:omap": omap,
                "ocel:omap_qualifiers": qualifiers,
                "ocel:vmap": {
                    "sim_case_id_attr": _case_id,
                    "step_attr": int(step_num),
                    "activity_duration_minutes_attr": float(round(dur_min, 2)),
                    "cost_attr": float(cost_eur),
                    "resource_attr": resource,
                    "activity_id_attr": act_id,
                    "gateway_id_attr": gw_id,
                    "chosen_target_after_gateway_attr": chosen_target,
                },
            }
            return ts_end

        # Execute token flow through the process graph
        curr_node = transitions[start_node][0]
        step = 1
        pending_gw: Optional[str] = None
        pending_target: Optional[str] = None

        while curr_node != end_node and step <= max_steps_per_case:
            if curr_node in activities_cfg:
                current_ts = record_activity(
                    curr_node,
                    step_num=step,
                    ts_start=current_ts,
                    gw_id=pending_gw,
                    chosen_target=pending_target,
                )
                pending_gw = None
                pending_target = None
                step += 1
                next_targets = transitions[curr_node]
                curr_node = next_targets[0]
            elif curr_node in parallel_gateways:
                pg = parallel_gateways[curr_node]
                branches = pg["branches"]
                join_before = pg["join_before"]
                branch_end_times: List[datetime] = []
                # Execute all parallel branches at the shared parallel step index
                # (preserving concurrent step_attr semantics from the parallel notebook)
                next_main_node = join_before
                for b_idx, branch_start in enumerate(branches):
                    if b_idx == 0 and branch_start == "Activity_Foerderbescheid_senden":
                        # Main continuing branch proceeds after parallel fork
                        ts_b = record_activity(branch_start, step_num=step, ts_start=current_ts)
                        branch_end_times.append(ts_b)
                        next_main_node = transitions[branch_start][0]
                    elif b_idx == 0 and branch_start == "Activity_Stelle_ausschreiben":
                        ts_b = record_activity(branch_start, step_num=step, ts_start=current_ts)
                        branch_end_times.append(ts_b)
                        next_main_node = transitions[branch_start][0]
                    else:
                        ts_b = record_activity(branch_start, step_num=step, ts_start=current_ts)
                        branch_end_times.append(ts_b)
                current_ts = max(branch_end_times)
                step += 1
                curr_node = next_main_node
            elif curr_node in gateways_cfg:
                # Variant-specific transition override if defined, else global gateway paths
                override = transitions.get(curr_node)
                paths = override if isinstance(override, list) else gateways_cfg[curr_node]["paths"]
                chosen = _choose_xor_target(paths, rng)
                pending_gw = curr_node
                pending_target = chosen
                curr_node = chosen
            else:
                raise KeyError(f"Unrecognized BPMN node in variant {variant!r}: {curr_node}")

    return {
        "ocel:global-log": {
            "ocel:version": "2.0",
            "ocel:ordering": "timestamp",
            "ocel:attribute-names": [
                "sim_case_id_attr",
                "step_attr",
                "activity_duration_minutes_attr",
                "cost_attr",
                "resource_attr",
                "activity_id_attr",
                "gateway_id_attr",
                "chosen_target_after_gateway_attr",
            ],
            "ocel:object-types": sorted({v["name"] for v in object_types_cfg.values()}),
            "meta": {
                "process_name": config.get("process_name", "BPMN Process"),
                "variant": variant,
                "num_cases": num_cases,
                "seed": seed,
            },
        },
        "ocel:events": ocel_events,
        "ocel:objects": ocel_objects,
    }


def summarize_ocel_log(ocel: Dict[str, Any]) -> Dict[str, Any]:
    """Compute structural & operational summary statistics of an OCEL 2.0 log."""
    events = ocel.get("ocel:events", {})
    objects = ocel.get("ocel:objects", {})
    activities = {e["ocel:activity"] for e in events.values()}
    resources = {e["ocel:vmap"].get("resource_attr") for e in events.values()}
    cases = {e["ocel:vmap"].get("sim_case_id_attr") for e in events.values()}
    obj_types = {o["ocel:type"] for o in objects.values()}
    return {
        "num_cases": len(cases),
        "num_events": len(events),
        "num_unique_activities": len(activities),
        "num_unique_resources": len(resources),
        "num_objects": len(objects),
        "num_object_types": len(obj_types),
        "avg_events_per_case": round(len(events) / max(len(cases), 1), 2),
    }


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Simulate a synthetic OCEL 2.0 event log from the HM Onboarding BPMN config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs" / "hm_onboarding.yaml",
        help="Path to declarative BPMN process YAML.",
    )
    parser.add_argument(
        "--variant",
        choices=["as_is", "parallel"],
        default="as_is",
        help="Process variant to simulate.",
    )
    parser.add_argument("--num-cases", type=int, default=1000, help="Number of cases to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "outputs" / "hm_onboarding_ocel.json",
        help="Destination OCEL 2.0 JSON path.",
    )
    args = parser.parse_args(argv)

    cfg = load_process_config(args.config)
    ocel = simulate_ocel_log(cfg, variant=args.variant, num_cases=args.num_cases, seed=args.seed)
    stats = summarize_ocel_log(ocel)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ocel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Simulated OCEL 2.0 log ({args.variant}) -> {args.output}")
    print(f"Summary: {json.dumps(stats)}")


if __name__ == "__main__":
    cli_main()
