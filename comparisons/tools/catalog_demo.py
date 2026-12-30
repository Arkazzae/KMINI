"""Run one English request against two catalogs. Neither call is executed."""

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT = "How much would a van from Paddington to Heathrow cost?"


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True, help="Trusted, unpacked KMINI 40M bundle")
    ap.add_argument(
        "--out", type=Path, help="Write proposals to a fresh file instead of verifying them"
    )
    args = ap.parse_args()
    root = args.model.resolve()
    sys.path.insert(0, str(root))
    import kmini

    assert Path(kmini.__file__).resolve().parent == root

    original = json.loads((root / "examples.json").read_bytes())
    alternate = copy.deepcopy(original)
    fare = next(tool for tool in alternate if tool["name"] == "estimate_fare")
    fare["name"] = "get_ride_quote"
    fare["parameters"] = {
        "type": "object",
        "properties": {
            "pickup": {"type": "string", "description": "Trip origin"},
            "destination": {"type": "string", "description": "Trip destination"},
            "vehicle": {"type": "string", "enum": ["car", "van", "bus"]},
        },
        "required": ["pickup", "destination", "vehicle"],
    }

    model = kmini.engine_for()
    demo = {"request": TEXT, "catalogs": []}
    for tools in (original, alternate):
        result = kmini.compare(model, TEXT, tools)
        assert not result["executed"] and result["status"] == "proposal"
        demo["catalogs"].append({"size": len(tools), "proposal": result["proposal"]})

    encoded = json.dumps(demo, ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(encoded + "\n")
    else:
        assert demo == json.loads((HERE / "catalog_demo.json").read_bytes())
    print(encoded)


if __name__ == "__main__":
    main()
