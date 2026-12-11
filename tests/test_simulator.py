from ocel_gnn.simulator import (
    get_project_root,
    load_process_config,
    parse_bpmn_xml,
    simulate_ocel_log,
    summarize_ocel_log,
)


def test_as_is_simulation_matches_paper_schema_and_determinism():
    cfg = load_process_config(get_project_root() / "configs" / "hm_onboarding.yaml")
    log1 = simulate_ocel_log(cfg, variant="as_is", num_cases=200, seed=42)
    log2 = simulate_ocel_log(cfg, variant="as_is", num_cases=200, seed=42)

    assert log1 == log2
    stats = summarize_ocel_log(log1)
    assert stats["num_cases"] == 200
    assert stats["num_unique_activities"] == 21
    assert stats["num_unique_resources"] == 5
    assert stats["num_object_types"] == 5
    assert stats["num_events"] > 2500


def test_parallel_simulation_executes_all_22_tasks():
    cfg = load_process_config(get_project_root() / "configs" / "hm_onboarding.yaml")
    log = simulate_ocel_log(cfg, variant="parallel", num_cases=300, seed=7)
    stats = summarize_ocel_log(log)
    assert stats["num_cases"] == 300
    assert stats["num_unique_activities"] == 22
    assert stats["num_object_types"] == 5


def test_parse_bpmn_xml_stdlib(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL">
      <bpmn:process id="Proc_Test">
        <bpmn:startEvent id="Start_1" name="Start"/>
        <bpmn:task id="Task_A" name="Create Offer"/>
        <bpmn:exclusiveGateway id="GW_1" name="Approved?"/>
        <bpmn:dataObjectReference id="DO_1" name="Contract"/>
        <bpmn:sequenceFlow id="Flow_1" sourceRef="Start_1" targetRef="Task_A"/>
        <bpmn:sequenceFlow id="Flow_2" sourceRef="Task_A" targetRef="GW_1"/>
      </bpmn:process>
    </bpmn:definitions>
    """
    bpmn_file = tmp_path / "mini.bpmn"
    bpmn_file.write_text(xml, encoding="utf-8")

    parsed = parse_bpmn_xml(bpmn_file)
    assert parsed["process_id"] == "Proc_Test"
    assert len(parsed["activities"]) == 1
    assert len(parsed["gateways"]) == 1
    assert len(parsed["data_objects"]) == 1
    assert len(parsed["sequence_flows"]) == 2
