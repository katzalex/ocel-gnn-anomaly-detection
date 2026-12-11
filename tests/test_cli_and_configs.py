import json

from ocel_gnn.simulator import get_project_root
from ocel_gnn.train import cli_main, load_training_config


def test_training_config_and_cli_dry_run(capsys):
    root = get_project_root()
    cfg = load_training_config(root / "configs" / "gat_default.yaml")
    assert cfg["model"]["decoder_type"] == "directed_mlp"

    cli_main(["--dry-run"])
    out = capsys.readouterr().out
    assert "Resolved OCEL-GNN Pipeline Plan" in out
    assert "directed_mlp" in out


def test_cli_simulate_only_runs_cleanly(capsys):
    cli_main(["--simulate-only", "--variant", "as_is"])
    out = capsys.readouterr().out
    assert "Simulation & Feature Validation Complete" in out
    assert "num_unique_activities': 21" in out


def test_demo_notebook_is_clean_and_colab_free():
    nb_path = get_project_root() / "notebooks" / "demo_ocel_gnn.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        assert "google.colab" not in src
        assert "/content/" not in src
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == []
