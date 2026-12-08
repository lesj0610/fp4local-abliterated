# SPDX-License-Identifier: Apache-2.0
"""What the scheduler and the model runner exchange about the latched gate.

The scheduler puts ``{ns, mode, x_bits, epoch}`` under :data:`ARG` in each
request's own sampling-params ``extra_args`` (resent with every new or resumed
request). The runner reports, for every row that ran a request's last prompt
token, ``(epoch, used bits, raw bits)``: the gate it applied to that token and
the raw gate the token scored. Gates travel as float32 bit patterns so that
equality is exact.
"""

import struct
from dataclasses import dataclass, fields

from vllm.v1.outputs import ModelRunnerOutput

ARG = "fp4local_ablit"
NS_KEY = "fp4la"
FRESH, SPEC = "fresh", "spec"


def g_to_bits(g: float) -> int:
    return struct.unpack("<I", struct.pack("<f", g))[0]


def bits_to_g(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def valid_g_bits(bits) -> bool:
    """A gate value the runner may apply: an int that encodes finite g in [0, 1]."""
    if type(bits) is not int or not 0 <= bits <= 0xFFFFFFFF:
        return False
    g = bits_to_g(bits)
    return g == g and 0.0 <= g <= 1.0  # NaN fails g == g


@dataclass(slots=True)
class GateReportOutput(ModelRunnerOutput):
    # request id -> (epoch, used gate bits, raw gate bits of token plen-1)
    ablit_report: dict[str, tuple[int, int, int]] | None = None


def with_report(out: ModelRunnerOutput, report) -> ModelRunnerOutput:
    if not report:
        return out
    kw = {f.name: getattr(out, f.name) for f in fields(ModelRunnerOutput)}
    return GateReportOutput(**kw, ablit_report=report)
