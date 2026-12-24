"""Single-element soil constitutive models for teaching."""
from .classic import DruckerPrager, LadeDuncan, MatsuokaNakai, MohrCoulomb, Tresca
from .critical import ModifiedCamClay, NorSand
from .hardening import HardeningSoil, HSSmall
from .hypo import HypoGIS, HypoIGS, HypoISA, Hypoplastic
from .labtests import TESTS, Setup, run
from .pm4 import PM4Sand, PM4Sand3D, PM4Silt
from .sanisand import Sanisand, SanisandMSf

MODELS = {m.key: m for m in (Tresca, MohrCoulomb, DruckerPrager, MatsuokaNakai, LadeDuncan, ModifiedCamClay, HardeningSoil, HSSmall, NorSand, Sanisand, SanisandMSf, PM4Sand, PM4Sand3D, PM4Silt, Hypoplastic, HypoIGS, HypoISA, HypoGIS)}

__all__ = ["MODELS", "TESTS", "Setup", "run"]
