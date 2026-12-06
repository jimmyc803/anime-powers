"""Registry of powers. The menu order follows this list: number key 1 = first entry.

To add a power: create powers/<name>.py with a Power subclass, import it here,
and append the class to POWERS.
"""

from powers.base import Power
from powers.rasengan import Rasengan

POWERS: list[type[Power]] = [
    Rasengan,
]

__all__ = ["POWERS", "Power"]
