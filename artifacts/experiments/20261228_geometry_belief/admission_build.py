"""Build another CPU reduction from the tested implementation. The original stays immutable."""

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
TEMP = ROOT / "run"


def build():
    text = (ROOT / "segment.cpp").read_text()
    for a, b in [
        ("*quality, float *answer", "*quality, const float *confidence, float *answer"),
        (
            "            den[h]+=w;",
            """            den[h]+=w;
            // The unreliable part of this match contributes a zero, also to 'how much I heard'.
            w*=confidence[a+j];""",
        ),
    ]:
        assert text.count(a) == 1
        text = text.replace(a, b)
    file = TEMP / "admission.cpp"
    file.write_text(text)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-O3",
            "-ffp-contract=off",
            "-fopenmp-simd",
            "-march=native",
            str(file),
            "-o",
            str(TEMP / "admission.so"),
        ],
        check=True,
    )


if __name__ == "__main__":
    build()
