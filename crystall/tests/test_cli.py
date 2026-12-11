"""Tests for lazy package imports, adapter-only DueCredit, and the mlipadapter CLI."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from crystall.cli import mlipadapter


class TestCLIAndLazyImports(unittest.TestCase):
    def test_lazy_imports_isolate_mlipadapter_from_core_and_prototypes(self) -> None:
        """Importing crystall and MLIPAdapter must not pull crystall.core, prototypes, or unrelated adapters."""
        code = (
            "import sys, crystall; "
            "assert 'crystall.core' not in sys.modules; "
            "assert 'crystall.calculators' not in sys.modules; "
            "from crystall import MLIPAdapter; "
            "assert 'crystall.core' not in sys.modules; "
            "assert 'crystall.prototypes' not in sys.modules; "
            "assert 'crystall.adapters.upetdos' not in sys.modules; "
            "import crystall.calculators as calc; "
            "assert calc._DUECREDIT_COLLECTOR is None; "
            "MLIPAdapter('CHGNet'); "
            "assert calc._DUECREDIT_COLLECTOR is not None; "
            "from duecredit import due; "
            "assert not due.active"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            res.returncode, 0, f"Subprocess failed:\n{res.stdout}\n{res.stderr}"
        )

    def test_mlipadapter_list_models_preserves_hf_token_guidance(self) -> None:
        """`mlipadapter --list` prints models, custom flags, and verbatim HF_TOKEN guidance without requiring <path>."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mlipadapter(["--list"])
        out = buf.getvalue()
        self.assertIn("ORB-D3", out)
        self.assertIn("--custom-precision=float32-high", out)
        self.assertIn("${HF_TOKEN}", out)

    def test_mlipadapter_help_documents_dispersion_constraints(self) -> None:
        """`mlipadapter --help` documents all flags, double-counting, and matching dispersion_xc."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                mlipadapter(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("--dispersion", help_text)
        self.assertIn("--dispersion-damping", help_text)
        self.assertIn("--dispersion-xc", help_text)
        self.assertIn("--dispersion-cutoff", help_text)
        self.assertIn("only active when --dispersion is set", help_text)
        self.assertIn("double-counting", help_text)
        self.assertIn("training functional", help_text)

    def test_mlipadapter_requires_positional_path(self) -> None:
        """Missing positional <path> when not using --list exits with code 2."""
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                mlipadapter(["--model", "ORB"])
        self.assertEqual(ctx.exception.code, 2)

    def test_mlipadapter_rejects_unknown_and_mismatched_custom_flags(self) -> None:
        """Unknown --custom-* flags, mismatched custom flags, and invalid D2 damping hard-fail."""
        with tempfile.TemporaryDirectory() as tmpdir:
            poscar = Path(tmpdir) / "0-Si2.vasp"
            poscar.write_text("dummy", encoding="utf-8")

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx_unknown:
                    mlipadapter(
                        [str(poscar), "--model", "ORB", "--custom-nonexistent", "val"]
                    )
            self.assertEqual(ctx_unknown.exception.code, 2)

            # --custom-damping is valid for ORB-D3, not for ORB
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx_mismatch:
                    mlipadapter([str(poscar), "--model", "ORB", "--custom-damping", "BJ"])
            self.assertEqual(ctx_mismatch.exception.code, 2)

            # D2 only supports 'zero' damping
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx_d2:
                    mlipadapter(
                        [
                            str(poscar),
                            "--model",
                            "ORB",
                            "--dispersion",
                            "d2",
                            "--dispersion-damping",
                            "bj",
                        ]
                    )
            self.assertEqual(ctx_d2.exception.code, 2)

    def test_mlipadapter_single_file_and_directory_dispatch(self) -> None:
        """CLI forwards positional path, --custom-<key>, dispersion options, and all optional flags cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            poscar = os.path.join(tmpdir, "0-Si2.vasp")
            with open(poscar, "w", encoding="utf-8") as f:
                f.write("dummy")

            mock_adapter = MagicMock()
            with patch(
                "crystall.adapters.mlips.MLIPAdapter", return_value=mock_adapter
            ) as mock_cls:
                mlipadapter(
                    [
                        poscar,
                        "--model",
                        "ORB",
                        "--device",
                        "cuda",
                        "--isif",
                        "2",
                        "--fmax",
                        "0.01",
                        "--optimizer",
                        "LBFGS",
                        "--persist-traj",
                        "--no-save-artifacts",
                        "--custom-precision",
                        "float64",
                        "--dispersion",
                        "d3",
                        "--dispersion-damping",
                        "zero",
                        "--dispersion-xc",
                        "pbesol",
                        "--dispersion-cutoff",
                        "18.5",
                    ]
                )

            mock_cls.assert_called_once_with(
                model_name="ORB",
                device="cuda",
                static=None,
                custom={"precision": "float64"},
                dispersion="d3",
                dispersion_damping="zero",
                dispersion_xc="pbesol",
                dispersion_cutoff=18.5,
                save_artifacts=False,
            )
            mock_adapter.setup_env.assert_called_once_with()
            mock_adapter.run_on_structure.assert_called_once_with(
                poscar,
                isif=2,
                optimizer="LBFGS",
                fmax=0.01,
                objectives=None,
                persist_traj=True,
            )

            mock_dir_adapter = MagicMock()
            out_dir = os.path.join(tmpdir, "out")
            with patch(
                "crystall.adapters.mlips.MLIPAdapter", return_value=mock_dir_adapter
            ) as mock_dir_cls:
                mlipadapter(
                    [
                        tmpdir,
                        "--model",
                        "MACE",
                        "--custom-head",
                        "mp_pbe",
                        "--batch",
                        "4",
                        "--results-dir",
                        out_dir,
                    ]
                )

            mock_dir_cls.assert_called_once_with(
                model_name="MACE",
                device="cpu",
                static=None,
                custom={"head": "mp_pbe"},
                dispersion=None,
                dispersion_damping=None,
                dispersion_xc="pbe",
                dispersion_cutoff=None,
                save_artifacts=True,
            )
            _, dir_kwargs = mock_dir_adapter.run_on_directory.call_args
            self.assertNotIn("mode", dir_kwargs)
            self.assertEqual(dir_kwargs["batch"], 4)
            self.assertEqual(dir_kwargs["results_dir"], out_dir)

            # Underscore custom keys in mlips.json map cleanly to dashed --custom-* flags
            fake_cfg = {"MockMLIP": {"custom": {"model_variant": "default"}}}
            mock_u_adapter = MagicMock()
            with (
                patch("crystall.cli._load_mlips_json", return_value=fake_cfg),
                patch(
                    "crystall.adapters.mlips.MLIPAdapter", return_value=mock_u_adapter
                ) as mock_u_cls,
            ):
                mlipadapter(
                    [
                        poscar,
                        "--model",
                        "MockMLIP",
                        "--custom-model-variant",
                        "custom-variant",
                    ]
                )
            self.assertEqual(
                mock_u_cls.call_args.kwargs["custom"],
                {"model_variant": "custom-variant"},
            )


if __name__ == "__main__":
    unittest.main()
