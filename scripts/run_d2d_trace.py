from msl.d2d.simulator import main as sim_main
from msl.d2d.stage_profile import main as profile_main


def main() -> int:
    profile_main()
    return sim_main()


if __name__ == "__main__":
    raise SystemExit(main())
