"""The error-weighting comparison (Q-10, P-02): the same small TCN corrector
trained with no weighting, ISO 226 and auditory bands, every fit scored on the
same validation takes with every measure.

    run.py --config <file> --output-dir <folder> --device <device>

writes `result.json` into the output folder: the comparison matrix (each fit's
mean unweighted, ISO 226 and ERB error on the validation takes), each fit's
error by validation position and by ERB band, and the matched differences
between fits by position. What the run shares and how it scores is in
`speaker_correction.weighting_comparison`. The device is the runner's; every
tensor is float64, which the CPU and CUDA take and `mps` does not.
"""

import argparse
import json
import pathlib
import tomllib

from speaker_correction.weighting_comparison import compare_weightings

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--device", required=True)  # cpu, cuda or mps
arguments = parser.parse_args()

config = tomllib.loads(pathlib.Path(arguments.config).read_text())
result = compare_weightings(
    config, device=arguments.device, log=lambda line: print(line, flush=True)
)

output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"wrote {output / 'result.json'}")
