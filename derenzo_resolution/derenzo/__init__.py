"""Effective resolution (FWHM per rod size) from a mini-Derenzo PET phantom image.

Modules: ``io`` (NIfTI via SimpleITK, rod template), ``locate`` (phantom and rod
slab, robust to outlier voxels), ``register`` (template pose), ``fit`` (FWHM per
rod size), ``pipeline`` (end to end), ``report`` (console, JSON, PDF),
``synthetic`` (test volumes with a known answer).
"""
from .io import NOMINAL_DIAMETERS, Template, Volume, load_template, load_volume
from .pipeline import RegistrationError, Result, analyze, analyze_volume

__all__ = ["NOMINAL_DIAMETERS", "Template", "Volume", "load_template", "load_volume",
           "RegistrationError", "Result", "analyze", "analyze_volume"]
__version__ = "1.0.0"
