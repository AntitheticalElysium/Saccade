"""Recreate the older-population scores and check the finished comparisons."""

import assess
import verify


def main():
    tags = [
        "percept" + suffix + "+" + name
        for suffix in ("", "+none", "+pooled")
        for name in ["original", "continued"]
    ]
    pairs = [
        ("percept+" + name, "percept" + s + "+" + name)
        for name in ["original", "continued"]
        for s in ["+none", "+pooled"]
    ]
    assess.grade("old", tags, pairs)
    verify.main()


if __name__ == "__main__":
    main()
