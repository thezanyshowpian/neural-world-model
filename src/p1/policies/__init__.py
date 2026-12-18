"""Policy prototypes (ticket p1-001). Throwaway prototypes, not the final src/data/policies."""
from .base import Policy, RandomPersist, LearnedPolicyHook  # noqa: F401
from .enduro import EnduroScripted  # noqa: F401
from .riverraid import RiverRaidScripted  # noqa: F401
from .atlantis import AtlantisFireRotation  # noqa: F401
from .riverraid_v2 import RiverRaidV2, read_fuel, death_cause  # noqa: F401
