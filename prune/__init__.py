"""
Pruning methods package with automatic method discovery and backward compatibility.
"""

# Registry-based imports (for dual-mask methods and custom variants)
from .registry import registry, auto_discover_methods

# Auto-discover standard methods (those with ts_sequential)
auto_discover_methods()

# Manually register methods with custom function names
try:
    from .sparsessm_summation import ts_sequential_sum
    registry._methods['sparsessm_summation'] = ts_sequential_sum
    registry._descriptions['sparsessm_summation'] = 'Summation-based importance aggregation'
except ImportError:
    pass

try:
    from .sparsessm_first_timestep import ts_sequential_first_t
    registry._methods['sparsessm_first_timestep'] = ts_sequential_first_t
    registry._descriptions['sparsessm_first_timestep'] = 'Use first timestep mask only'
except ImportError:
    pass

try:
    from .sparsessm_first_stable import ts_sequential_first_stable
    registry._methods['sparsessm_first_stable'] = ts_sequential_first_stable
    registry._descriptions['sparsessm_first_stable'] = 'Use first stable timestep mask'
except ImportError:
    pass

try:
    from .sparsessm_timestep_analysis import ts_sequential as ts_sequential_timestep
    registry._methods['sparsessm_timestep_analysis'] = ts_sequential_timestep
    registry._descriptions['sparsessm_timestep_analysis'] = 'Record per-timestep masks for analysis'
except ImportError:
    pass

try:
    from .dual_mask_method import dual_mask_sequential
    registry._methods['dual_mask'] = dual_mask_sequential
    registry._descriptions['dual_mask'] = 'Dual-mask dynamic pruning (per-timestep before stability)'
except ImportError:
    pass

try:
    from .true_dual_mask_method import true_dual_mask_sequential
    registry._methods['true_dual_mask'] = true_dual_mask_sequential
    registry._descriptions['true_dual_mask'] = 'True dual-mask (2 masks: t=0 and t=1-2047 voting)'
except ImportError:
    pass

try:
    from .true_dual_mask_cascaded_method import true_dual_mask_cascaded_sequential
    registry._methods['true_dual_mask_cascaded'] = true_dual_mask_cascaded_sequential
    registry._descriptions['true_dual_mask_cascaded'] = 'True dual-mask CASCADED (mask_0 applied before mask_final generation)'
except ImportError:
    pass

# Star imports for backward compatibility and upstream methods
from prune.sparsessm import *
from prune.magnitude import *
from prune.sparsegpt import *
from prune.structure_ts import *
from prune.sparsessm_da import *
from prune.sparsessm_semi import *
from prune.mag_semi import *
from prune.mag_st import *
from prune.sparsegpt_ext import *
from prune.sparsessm_dev import *
from prune.sparsessm_stru_dev import *
from prune.sparsessm_no_ts import *

__all__ = ['registry', 'auto_discover_methods']
