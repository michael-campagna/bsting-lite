"""Generate a small FCI test grid via Zoidberg, for use as a bsting_lite fixture.

Thin wrapper around zoidberg.utils.generate_grid's CLI -- invokes Zoidberg as
a library, writes output only under bsting_lite/tests/fixtures/, never into the
zoidberg checkout itself (see the plan's scope constraint).

Requires a vacuum + finite-beta MGRID pair and a vessel boundary file, e.g.
the bundled Eos/Helios equilibria under
/home/mc9352/zoidberg/equilibria_and_shapes/. Finding a valid (start_r,
start_z) seed point inside the plasma for a given vessel is equilibrium
-specific and not automated here -- pass known-good values.

Usage:
    python scripts/gen_test_grid.py \
        --vmgrid /path/to/mgrid_vacuum.nc \
        --pmgrid /path/to/mgrid_plasma.nc \
        --vessel /path/to/vessel.dill \
        --start_r 1.5 --start_z 0.0 \
        --nx 8 --ny 8 --nz 8 \
        --out tests/fixtures/my_test_grid.fci.grid.nc
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ZOIDBERG_GENERATE_GRID = Path("/home/mc9352/zoidberg/zoidberg/utils/generate_grid.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vmgrid", required=True)
    parser.add_argument("--pmgrid", required=True)
    parser.add_argument("--vessel", required=True)
    parser.add_argument("--start_r", type=float, required=True)
    parser.add_argument("--start_z", type=float, required=True)
    parser.add_argument("--nx", type=int, default=8)
    parser.add_argument("--ny", type=int, default=8)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--out", required=True, help="Destination path under bsting_lite/")
    args = parser.parse_args()

    out_path = Path(args.out).resolve()
    bsting_lite_root = Path(__file__).resolve().parent.parent
    if bsting_lite_root not in out_path.parents:
        sys.exit(f"Refusing to write outside bsting_lite/: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # generate_grid.py writes next to the vessel file with a fixed name, so
    # run it in a scratch dir and copy the result to --out afterwards --
    # never write into the vessel file's own (zoidberg-owned) directory.
    with tempfile.TemporaryDirectory() as tmp:
        vessel_copy = Path(tmp) / Path(args.vessel).name
        shutil.copy(args.vessel, vessel_copy)
        gridname = "generated.fci.grid.nc"
        subprocess.run(
            [
                sys.executable,
                str(ZOIDBERG_GENERATE_GRID),
                "--nx", str(args.nx),
                "--ny", str(args.ny),
                "--nz", str(args.nz),
                "--vmgrid", args.vmgrid,
                "--pmgrid", args.pmgrid,
                "--vessel", str(vessel_copy),
                "--start_r", str(args.start_r),
                "--start_z", str(args.start_z),
                "--gridname", gridname,
            ],
            check=True,
        )
        shutil.copy(vessel_copy.parent / gridname, out_path)

    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
