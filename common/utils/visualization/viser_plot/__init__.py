"""Expose one offline-first facade for stock-viser 3D visualization.

Importing and constructing :class:`ViserPlot` do not start a server. Online
viewing begins only when callers explicitly request it.
"""

from .viewer import ViserPlot

__all__ = ["ViserPlot"]
