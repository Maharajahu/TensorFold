"""Serve the BLACKFURY Inkling 2 Mini v1.0.1 source build on an RTX 5090."""
import argparse
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent

def configuration(binary, model, drafter, context, port):
    profile = json.loads((HERE / "profile.json").read_bytes())
    binary = Path(binary).resolve(strict=True)
    kernel = binary.with_name("blackfury-inkling-kernels.dll")
    if not kernel.is_file():
        raise FileNotFoundError(kernel)
    model = Path(model).resolve(strict=True)
    draft = Path(drafter).resolve(strict=True)
    for directory in (model, draft):
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(directory / "config.json")
    args = [str(binary), "serve", str(model), *profile["args"]]
    for flag, value in (("--context", context), ("--port", port), ("--chat-template", HERE / "inkling2-mini.jinja"), ("--drafter", draft)):
        args[args.index(flag) + 1] = str(value)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("BF_", "TF_", "TENSORFOLD_", "INKLING_"))}
    env.update(profile["tuning"])
    env["BF_INKLING_RELEASE_ROUTE"] = "1"
    env["PATH"] = str(binary.parent) + os.pathsep + env.get("PATH", "")
    return args, env

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("drafter", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("zig-out/native/bin/tensorfold-native.exe"))
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--port", type=int, default=30953)
    opts = parser.parse_args()
    cmd, environment = configuration(opts.binary, opts.model, opts.drafter, opts.context, opts.port)
    raise SystemExit(subprocess.call(cmd, env=environment))
