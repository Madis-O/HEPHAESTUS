#test_v05_ux_and_mcp.py  tests for public API, presets, binary STL reader, CLI, and MCP server
# proves zero-dep JSON-RPC 2.0 MCP tools, preset TOML generation, and STL disk auditing all work cross-platform.

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hephaestus import api
from hephaestus.cli import main as cli_main
from hephaestus.core.grid import VoxelGrid
from hephaestus.core.stl import MeshAuditError, export_watertight_stl, write_binary_stl
from hephaestus.mcp_server import TOOLS, handle_request


class V05UxAndMcpTests(unittest.TestCase):
    def test_doctor_and_all_presets_and_materials_validate(self) -> None:
        doc = api.doctor()
        self.assertIn("os", doc)
        self.assertIn("mgcg", doc)
        self.assertIn("calculix", doc)

        catalog = api.list_presets()
        self.assertGreaterEqual(len(catalog["presets"]), 5)
        self.assertGreaterEqual(len(catalog["materials"]), 7)

        with tempfile.TemporaryDirectory() as tmp:
            for preset in catalog["presets"]:
                for mat in ("Al6061-T6", "Ti6Al4V", "PLA"):
                    out = Path(tmp) / f"{preset}_{mat}.toml"
                    written = api.init_spec(preset, out, material=mat)
                    info = api.inspect_spec(written)
                    self.assertGreater(info["n_elems"], 0)
                    self.assertGreater(info["n_dofs"], 0)
                    self.assertEqual(info["material"]["name"], mat)

    def test_audit_stl_file_roundtrip_and_truncated_fails_loud(self) -> None:
        grid = VoxelGrid(6, 4, 4, dx=4.0)
        rho = np.ones(grid.n_elem, dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            good_stl = Path(tmp) / "good.stl"
            export_watertight_stl(rho, grid, good_stl)
            audit = api.audit_stl(good_stl)
            self.assertTrue(audit["watertight"])
            self.assertEqual(audit["boundary_edges"], 0)
            self.assertEqual(audit["non_manifold_edges"], 0)
            self.assertEqual(audit["flipped_edges"], 0)

            # drop 1 triangle and write back -> must report NOT watertight
            from hephaestus.core.stl import read_binary_stl

            verts, faces = read_binary_stl(good_stl)
            leaky_stl = Path(tmp) / "leaky.stl"
            write_binary_stl(leaky_stl, verts, faces[:-1])
            leaky_audit = api.audit_stl(leaky_stl)
            self.assertFalse(leaky_audit["watertight"])
            self.assertGreater(leaky_audit["boundary_edges"], 0)

            # truncated bytes -> must fail loud
            trunc_stl = Path(tmp) / "trunc.stl"
            trunc_stl.write_bytes(good_stl.read_bytes()[:90])
            with self.assertRaises(MeshAuditError):
                api.audit_stl(trunc_stl)

    def test_mcp_jsonrpc_handshake_and_tools(self) -> None:
        init_resp = handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
        )
        self.assertEqual(init_resp["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "hephaestus")

        self.assertIsNone(handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}))

        list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = {t["name"] for t in list_resp["result"]["tools"]}
        self.assertEqual(names, {t["name"] for t in TOOLS})

        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "mcp_beam.toml"
            c_resp = handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "create_spec",
                        "arguments": {
                            "preset": "cantilever",
                            "out_path": str(spec_p),
                            "material": "Ti6Al4V",
                            "overrides": {"voxel_mm": 4.0, "volume_fraction": 0.4},
                        },
                    },
                }
            )
            self.assertFalse(c_resp["result"]["isError"])
            payload = json.loads(c_resp["result"]["content"][0]["text"])
            self.assertEqual(payload["inspect"]["material"]["name"], "Ti6Al4V")
            self.assertEqual(payload["inspect"]["volume_fraction"], 0.4)

    def test_cli_ux_subcommands_emit_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec_p = Path(tmp) / "cli_beam.toml"
            for argv in (
                ["doctor", "--json"],
                ["init", "cantilever", "-o", str(spec_p), "--material", "Al7075-T6", "--json"],
                ["inspect", str(spec_p), "--json"],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(argv)
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
