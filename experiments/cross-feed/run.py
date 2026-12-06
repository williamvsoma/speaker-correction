"""The cross-feed sensitivity check (D-26, Q-05, P-23): strict, loose and
uncapped linear fits through one forward model, compared by mic error on
validation takes and by the opposite over direct output by frequency.

    run.py --config <file> --output-dir <folder> --device <device>

writes `result.json` and `plot.svg` into the output folder. `result.json`
holds each fit's validation error per take and per position, overall and in
the 80-250 Hz band, the paired differences between fits (each take's value
kept), the bass-cap diagnostic (Q-05), the P-23 band reading, and each fit's
cross-feed by frequency region with the capped fits' check against the
enforcement tolerance. `plot.svg` draws both solo directions and the cap
curves. What the run shares and how it scores is in
`speaker_correction.cross_feed_comparison`. The fits run on the CPU; the
device is recorded.
"""

import argparse
import json
import pathlib
import tomllib

from speaker_correction.cross_feed_comparison import compare_cross_feed, cross_feed_plot

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--config", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--device", required=True)  # cpu, cuda or mps
arguments = parser.parse_args()

config = tomllib.loads(pathlib.Path(arguments.config).read_text())
result = compare_cross_feed(
    config, device=arguments.device, log=lambda line: print(line, flush=True)
)

output = pathlib.Path(arguments.output_dir)
output.mkdir(parents=True, exist_ok=True)
(output / "plot.svg").write_text(cross_feed_plot(result))
(output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(f"wrote {output / 'result.json'} and {output / 'plot.svg'}")
