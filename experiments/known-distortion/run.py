"""The known-distortion run (P-09, P-03, P-05, P-32): Route A's small-network
positive control on simulated speakers with planted distortion.

    run.py --config <file> --output-dir <folder> --device <device>

writes `result.json` into the output folder: the arrivals recovered from the
sweeps against those planted, the objective on the aligned start, the loss
terms before and after joint training, predicted against true improvement on
fresh excerpts at the modelled positions, the linear-only baseline tuned on
validation, and bypass, linear and joint scored once on the locked batch on
the simulator's truth, paired by excerpt, level and position, with the planted
distortion and the distortion remaining kept apart. `workload` records the
run's sizes, beside which the job runner records its peak GPU memory. What the
run does is in `speaker_correction.known_distortion`. The device is the
runner's; every tensor is float64, which the CPU and CUDA take and `mps` does
not.
"""

import argparse
import json
import pathlib
import tomllib

from speaker_correction.known_distortion import run_known_distortion

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--device", required=True)  # cpu, cuda or mps
arguments = parser.parse_args()

config = tomllib.loads(pathlib.Path(arguments.config).read_text())
result = run_known_distortion(
    config, device=arguments.device, log=lambda line: print(line, flush=True)
)

output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"wrote {output / 'result.json'}")
