#!/usr/bin/env python3
"""CLI entrypoint for the end-to-end BPMN -> OCEL 2.0 -> HeteroGAT anomaly pipeline."""

from ocel_gnn.train import cli_main

if __name__ == "__main__":
    cli_main()
