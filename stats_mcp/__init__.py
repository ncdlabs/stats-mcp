"""stats-mcp: deterministic science & math MCP server.

The compute modules are flat siblings (core, physics, ...) that import
each other by bare name, both in a source checkout and inside this
package. Putting the package directory on sys.path makes those imports
resolve identically in both layouts.
"""
import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in _sys.path:
    _sys.path.insert(0, _here)

__version__ = "1.4.0"
