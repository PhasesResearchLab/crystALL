"""Command-line entry points for crystALL."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

_RESERVED_CUSTOM_KEYS = {"device", "SFY_PATH"}
_STATIC_FALLBACK_MAP = {
    "alignn": "AlignnAdapter",
    "deepaw": "DeePAWAdapter",
    "matgl": "MatGLAdapter",
    "phonax": "PhonaxAdapter",
    "upet-dos": "UPETDosAdapter",
    "upetdos": "UPETDosAdapter",
}


def _load_mlips_json() -> dict[str, Any]:
    json_path = Path(__file__).resolve().parent / "adapters" / "mlips.json"
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def _resolve_static_adapters(
    names: Sequence[str], parser: argparse.ArgumentParser
) -> list[Any]:
    from importlib.metadata import entry_points
    import crystall.adapters as adapters_pkg

    ep_map = {
        ep.name.lower(): ep for ep in entry_points(group="crystall.calculators")
    }
    instances: list[Any] = []
    for raw_name in names:
        key = raw_name.lower()
        if key in ep_map:
            cls = ep_map[key].load()
        elif key in _STATIC_FALLBACK_MAP:
            cls = getattr(adapters_pkg, _STATIC_FALLBACK_MAP[key])
        else:
            available = sorted(
                {ep.name for ep in ep_map.values()}
                | {"ALIGNN", "DeePAW", "MatGL", "Phonax", "UPET-DOS"}
            )
            parser.error(
                f"Unknown static adapter '{raw_name}'. Available: {', '.join(available)}"
            )
        instances.append(cls())
    return instances


def _build_mlipadapter_parser(
    config: dict[str, Any],
) -> tuple[argparse.ArgumentParser, list[str]]:
    parser = argparse.ArgumentParser(
        prog="mlipadapter",
        description=(
            "Run crystALL MLIPAdapter structure relaxation on a single file or "
            "a directory of structure files."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        help=(
            "Path to a structure file or a directory of structure files "
            "(e.g., 0-Si2.vasp, ./POSCAR, ./candidates/)"
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="CHGNet",
        help=(
            "MLIP model name defined in mlips.json "
            "(default: CHGNet; e.g., ORB, MACE, SevenNet, UMA)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Hardware backend for inference (default: cpu; e.g., cpu, cuda)",
    )
    parser.add_argument(
        "--isif",
        type=int,
        default=8,
        help=(
            "VASP-style ISIF relaxation mode (default: 8; e.g., -1 static, "
            "2 ions only, 3 ions+cell+volume, 8 ions+volume)"
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="FIRE",
        help="ASE geometry optimizer algorithm (default: FIRE; e.g., FIRE, LBFGS)",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help=(
            "Maximum atomic force convergence threshold in eV/A "
            "(default: 0.05; e.g., 0.05, 0.01)"
        ),
    )
    parser.add_argument(
        "--objectives",
        nargs="+",
        default=None,
        metavar="CODE",
        help=(
            "Subset of objective codes to compute instead of all adapter objectives "
            "(default: all; e.g., ORB_RELAX_E ORB_RELAX_EF)"
        ),
    )
    parser.add_argument(
        "--persist-traj",
        action="store_true",
        default=False,
        help=(
            "Keep intermediate ASE .traj relaxation trajectory files on disk "
            "(default: False)"
        ),
    )
    parser.add_argument(
        "--file-format",
        type=str,
        default=None,
        help=(
            "Explicit input structure format override when extension is non-standard "
            "(default: auto-detect; e.g., poscar, cif, xyz)"
        ),
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help=(
            "Number of structures per worker chunk in directory mode "
            "(default: all pending files in one batch; e.g., 50, 100)"
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help=(
            "Explicit output directory for relaxed structures in directory mode "
            "(default: sibling '<model>_<input_dir>'; e.g., ./relaxed_out)"
        ),
    )
    parser.add_argument(
        "--static",
        nargs="+",
        default=None,
        metavar="ADAPTER",
        help=(
            "Static property adapters to pipe onto relaxed structures "
            "(default: None; e.g., MatGL ALIGNN Phonax)"
        ),
    )
    parser.add_argument(
        "--save-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include/persist non-scalar artifact objectives such as relaxed structures "
            "(default: True; pass --no-save-artifacts to disable)"
        ),
    )
    parser.add_argument(
        "--list",
        "--list-models",
        action="store_true",
        dest="list_models",
        help=(
            "List all configured MLIP models, supported OS/devices, and "
            "default --custom-<key> settings, then exit"
        ),
    )

    disp_group = parser.add_argument_group(
        "Dispersion corrections (torch-dftd)",
        (
            "Optional DFT-D2 / DFT-D3 van der Waals corrections summed onto the MLIP "
            "calculator via ASE SumCalculator + torch-dftd. All --dispersion-* sub-flags "
            "are only active when --dispersion is set (ignored when --dispersion is None). "
            "Important: (1) avoid double-counting dispersion on MLIPs that already "
            "include dispersion corrections (e.g., ORB-D3 or MBD-corrected models); "
            "(2) --dispersion-xc must match the reference DFT functional of the selected "
            "MLIP model (e.g., 'pbe' for MPtrj/OMat24-trained potentials)."
        ),
    )
    disp_group.add_argument(
        "--dispersion",
        type=str.lower,
        choices=["d2", "d3"],
        default=None,
        help=(
            "Enable DFT-D2 or DFT-D3 dispersion correction (default: None; e.g., d3, d2). "
            "Do not combine with MLIPs that already account for dispersion (double-counting)"
        ),
    )
    disp_group.add_argument(
        "--dispersion-damping",
        type=str.lower,
        default=None,
        metavar="SCHEME",
        help=(
            "Damping function; only active when --dispersion is set "
            "(default: 'bj' for d3, 'zero' for d2; e.g., bj, zero, bjm, zerom — d2 only accepts zero)"
        ),
    )
    disp_group.add_argument(
        "--dispersion-xc",
        type=str.lower,
        default="pbe",
        metavar="XC",
        help=(
            "XC functional for dispersion damping parameters; only active when --dispersion "
            "is set. Must match the underlying MLIP's training functional "
            "(default: pbe; e.g., pbe, pbesol, revpbe, rpbe, tpss, pbe0)"
        ),
    )
    disp_group.add_argument(
        "--dispersion-cutoff",
        type=float,
        default=None,
        metavar="ANGSTROM",
        help=(
            "Pairwise dispersion cutoff radius in Angstrom with polynomial smoothing; "
            "only active when --dispersion is set (default: 40 Bohr ~ 21.17 A; e.g., 15.0, 21.17)"
        ),
    )

    all_custom_keys = sorted(
        {
            k
            for entry in config.values()
            for k in entry.get("custom", {})
            if k not in _RESERVED_CUSTOM_KEYS
        }
    )
    custom_group = parser.add_argument_group(
        "MLIP custom overrides",
        "Model-specific overrides from mlips.json (run `mlipadapter --list` to inspect keys and defaults per model).",
    )
    for key in all_custom_keys:
        dash_flag = f"--custom-{key.replace('_', '-')}"
        flags = [dash_flag, f"--custom-{key}"] if "_" in key else [dash_flag]
        custom_group.add_argument(
            *flags,
            dest=f"custom__{key}",
            default=None,
            metavar="VALUE",
            help=f"Override mlips.json custom['{key}'] for models exposing that key",
        )

    return parser, all_custom_keys


def mlipadapter(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for standalone MLIPAdapter execution."""
    config = _load_mlips_json()
    parser, all_custom_keys = _build_mlipadapter_parser(config)
    args = parser.parse_args(argv)

    if args.list_models:
        for name, meta in config.items():
            oses = ",".join(
                str(x) for x in meta.get("os", ["windows", "macos", "linux"])
            )
            devs_raw = meta.get("device", ["cpu", "cuda"])
            devs = ",".join(
                str(x)
                for x in (devs_raw if isinstance(devs_raw, list) else [devs_raw])
            )
            print(f"{name:<14} os={oses}  device={devs}")
            for k, v in meta.get("custom", {}).items():
                print(f"  --custom-{k.replace('_', '-')}={v}")
        return

    if not args.path:
        parser.error("the following arguments are required: path")

    if args.model not in config:
        parser.error(
            f"Model '{args.model}' not found. Available: {', '.join(config.keys())}"
        )

    custom = {
        k: getattr(args, f"custom__{k}")
        for k in all_custom_keys
        if getattr(args, f"custom__{k}") is not None
    }
    allowed_custom = set(config[args.model].get("custom", {})) - _RESERVED_CUSTOM_KEYS
    invalid_custom = sorted(set(custom) - allowed_custom)
    if invalid_custom:
        bad = ", ".join(f"--custom-{k.replace('_', '-')}" for k in invalid_custom)
        allowed = (
            ", ".join(
                f"--custom-{k.replace('_', '-')}" for k in sorted(allowed_custom)
            )
            or "none"
        )
        parser.error(
            f"Unsupported custom option(s) for model '{args.model}': {bad} "
            f"(allowed: {allowed})"
        )

    if not os.path.exists(args.path):
        print(
            f"Error: The specified path does not exist: {args.path}", file=sys.stderr
        )
        sys.exit(1)
    if not (os.path.isfile(args.path) or os.path.isdir(args.path)):
        print(
            f"Error: The specified path is neither a regular file nor a directory: {args.path}",
            file=sys.stderr,
        )
        sys.exit(1)

    from crystall.adapters.mlips import MLIPAdapter

    static_adapters = (
        _resolve_static_adapters(args.static, parser) if args.static else None
    )
    try:
        adapter = MLIPAdapter(
            model_name=args.model,
            device=args.device,
            static=static_adapters,
            custom=custom or None,
            dispersion=args.dispersion,
            dispersion_damping=args.dispersion_damping,
            dispersion_xc=args.dispersion_xc,
            dispersion_cutoff=args.dispersion_cutoff,
            save_artifacts=args.save_artifacts,
        )
    except ValueError as exc:
        parser.error(str(exc))

    adapter.setup_env()

    run_kwargs: dict[str, Any] = {
        "isif": args.isif,
        "optimizer": args.optimizer,
        "fmax": args.fmax,
        "objectives": args.objectives,
        "persist_traj": args.persist_traj,
    }
    if args.file_format is not None:
        run_kwargs["file_format"] = args.file_format

    if os.path.isfile(args.path):
        adapter.run_on_structure(args.path, **run_kwargs)
    else:
        if args.batch is not None:
            run_kwargs["batch"] = args.batch
        if args.results_dir is not None:
            run_kwargs["results_dir"] = args.results_dir
        adapter.run_on_directory(args.path, **run_kwargs)


if __name__ == "__main__":
    mlipadapter()
