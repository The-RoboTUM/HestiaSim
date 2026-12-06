"""Load every module in HestiaSim/module and list the problems module_rules.check() finds. Exit code 1 if any.

    cd module/scripts
    uv run --no-project --with pyyaml --with numpy python check_modules.py            # all modules
    uv run --no-project --with pyyaml --with numpy python check_modules.py mixer_station
"""

import sys

import module_rules as mr


def main():
    names = sys.argv[1:] or mr.module_names()
    total = 0
    for name in names:
        m = mr.load_module(name)
        print(f"{name}: {len(m['problems'])} problem(s)")
        for p in m["problems"]:
            print("  -", p)
        total += len(m["problems"])
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
