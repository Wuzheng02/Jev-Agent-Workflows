"""Run one Jev evaluation using the matching Hugging Face dataset."""
import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "wuuuuuz/Jev-Agent-Workflows"
REVISION = "ea65c24c5f9cdd41b337a174ce256d2c42b89dc0"
RUNNERS = {
    "gui": ("GUI.py", "--data", "GUI.json"),
    "skills": ("skill_domain.py", "--data", "skill_domain.json"),
    "search": ("search_domain.py", "--data", "search_domain.json"),
    "dialogue": ("personality_domain.py", "--data-file", "Personality.json"),
    "science": ("ai4sci.py", "--bench", "ai4sci_bench.json"),
    "embodied": ("Embodied.py", "--data", "Embodied.json"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=RUNNERS)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="options for the domain runner")
    args = parser.parse_args()
    runner, flag, filename = RUNNERS[args.domain]
    command = [sys.executable, str(Path(__file__).resolve().parent / "code" / runner)]
    if not any(option in ("-h", "--help", flag) or option.startswith(flag + "=")
               for option in args.options):
        path = hf_hub_download(DATASET, filename, repo_type="dataset", revision=REVISION)
        command.extend([flag, path])
    return subprocess.run(command + args.options).returncode


if __name__ == "__main__":
    sys.exit(main())
