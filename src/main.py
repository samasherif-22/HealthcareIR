
import os
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"

# The validation tests contain the expected values of the original
# Healthcare dataset, so they only run when the default dataset is used.
USING_DEFAULT_DATASET = (
    "IR_DATA_DIR" not in os.environ
    and "IR_OUTPUT_DIR" not in os.environ
)


def run_module(filename, description, extra_args=None):
    script_path = SRC_DIR / filename

    print("\n" + "=" * 65)
    print(description)
    print("=" * 65)

    subprocess.run(
        [sys.executable, str(script_path)] + (extra_args or []),
        cwd=PROJECT_DIR,
        check=True
    )

    print(f"\n{description} completed successfully.")


def main():
    print("=" * 65)
    print("INFORMATION RETRIEVAL SYSTEM")
    print("=" * 65)

    # Any extra argument (for example -i) is passed to retrieval.py.
    retrieval_args = sys.argv[1:]

    try:
        run_module(
            "positional_index.py",
            "PART A - POSITIONAL INDEX"
        )

        if USING_DEFAULT_DATASET:
            run_module(
                "test_positional_index.py",
                "PART A - POSITIONAL INDEX VALIDATION"
            )

        run_module(
            "retrieval.py",
            "PART B - RETRIEVAL AND RANKING",
            retrieval_args
        )

        if USING_DEFAULT_DATASET:
            run_module(
                "retrieval_test.py",
                "PART B - RETRIEVAL VALIDATION"
            )
        else:
            print(
                "\nValidation tests skipped: they are written for the "
                "default Healthcare dataset."
            )

        print("\n" + "=" * 65)
        print("PROJECT EXECUTION COMPLETED SUCCESSFULLY")
        print("=" * 65)

    except subprocess.CalledProcessError as error:
        print("\nPROJECT EXECUTION FAILED.")
        print("Failed script:", error.cmd)
        sys.exit(1)


if __name__ == "__main__":
    main()
