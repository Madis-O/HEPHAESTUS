#__main__.py  module entrypoint for `python -m hephaestus`
# hands straight off to cli.main so there's only one command surface.

import sys

from hephaestus.cli import main

if __name__ == "__main__":
    sys.exit(main())
