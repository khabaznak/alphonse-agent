"""Start the frozen daemon through its package so relative imports resolve."""

import os
import sys

if getattr(sys, "frozen", False):
    os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(sys._MEIPASS, "tokenizer")

from alphonse.agent_v2.daemon import main


if __name__ == "__main__":
    main()
