# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "llama-extract-bench @ git+https://github.com/run-llama/ExtractBench.git@57b6e279488f07ffa5f6f7f717a1262d9c645ced",
#   "pypdf[crypto]>=7.4.2",
# ]
# ///
"""Generate Pro rows with the Pro scorer, independently of the v1.2 pin."""

from leaderboard_row import main

if __name__ == "__main__":
    main(pro=True)
