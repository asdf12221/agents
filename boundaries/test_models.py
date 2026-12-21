"""Exercise native and forced conditions on tiny real transformers."""

import sys
from controlprobe.test_models import test
from . import heads

if __name__ == "__main__":
    test(sys.argv[1], (heads,))
