#!/usr/bin/env python3
from msl.d2d.hdc_profile import main as profile_main
from msl.d2d.simulate import main as sim_main


def main() -> int:
    profile_main()
    return sim_main()


if __name__ == "__main__":
    raise SystemExit(main())
