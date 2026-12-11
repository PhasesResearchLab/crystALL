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
            available = sorted({ep.name for ep in ep_map.values()} | {"ALIGNN", "DeePAW", "MatGL", "Phonax", "UPET-DOS"})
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
        description="Run crystALL MLIPAdapter relaxation on a structure file or directory.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="Path to a structure file or a directory of structure files",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="CHGNet",
        help="MLIP model name from mlips.json (default: CHGNet)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device backend to use, e.g. cpu or cuda (default: cpu)",
    )
    parser.add_argument(
        "--isif",
        type=int,
        default=8,
        help="ISIF relaxation flag: -1, 2, 3, 4, 5, 6, 7, or 8 (default: 8)",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="FIRE",
        help="ASE optimizer name: FIRE or LBFGS (default: FIRE)",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="Force convergence threshold in eV/A (default: 0.05)",
    )
    parser.add_argument(
        "--objectives",
        nargs="+",
        default=None,
        metavar="CODE",
        help="Optional subset of objective codes to compute (default: all)",
    )
    parser.add_argument(
        "--persist-traj",
        action="store_true",
        default=False,
        help="Persist ASE .traj files after relaxation (default: False)",
    )
    parser.add_argument(
        "--file-format",
        type=str,
        default=None,
        help="Optional input structure format override, e.g. poscar, cif, xyz",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Optional batch chunk size when processing a directory",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Optional output directory for relaxed structures in directory mode",
    )
    parser.add_argument(
        "--static",
        nargs="+",
        default=None,
        metavar="ADAPTER",
        help="Optional static adapters to pipe onto relaxed structures (e.g. MatGL ALIGNN)",
    )
    parser.add_argument(
        "--save-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save/include artifact objectives (default: True)",
    )
    parser.add_argument(
        "--list",
        "--list-models",
        action="store_true",
        dest="list_models",
        help="List available MLIP models, supported OS/devices, and --custom-<key> defaults",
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
        "Model-specific overrides from mlips.json (run `mlipadapter --list` to inspect keys per model).",
    )
    for key in all_custom_keys:
        dash_flag = f"--custom-{key.replace('_', '-')}"
        flags = [dash_flag, f"--custom-{key}"] if "_" in key else [dash_flag]
        custom_group.add_argument(
            *flags,
            dest=f"custom__{key}",
            default=None,
            metavar="VALUE",
            help=f"Override custom['{key}'] for supporting MLIP models",
        )

    return parser, all_custom_keys


def mlipadapter(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for standalone MLIPAdapter execution."""
    config = _load_mlips_json()
    parser, all_custom_keys = _build_mlipadapter_parser(config)
    args = parser.parse_args(argv)

    if args.list_models:
        for name, meta in config.items():
            oses = ",".join(str(x) for x in meta.get("os", ["windows", "macos", "linux"]))
            devs_raw = meta.get("device", ["cpu", "cuda"])
            devs = ",".join(
                str(x) for x in (devs_raw if isinstance(devs_raw, list) else [devs_raw])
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
            ", ".join(f"--custom-{k.replace('_', '-')}" for k in sorted(allowed_custom))
            or "none"
        )
        parser.error(
            f"Unsupported custom option(s) for model '{args.model}': {bad} "
            f"(allowed: {allowed})"
        )

    if not os.path.exists(args.path):
        print(f"Error: The specified path does not exist: {args.path}", file=sys.stderr)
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
    adapter = MLIPAdapter(
        model_name=args.model,
        device=args.device,
        static=static_adapters,
        custom=custom or None,
        save_artifacts=args.save_artifacts,
    )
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
