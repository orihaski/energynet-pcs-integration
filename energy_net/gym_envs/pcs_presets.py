"""Named PCSEnv configurations.

`realistic_home` turns on the optional consumption, storage, and production
features. Battery numbers are the illustrative PR #4 example, not a data sheet.
"""

from energy_net.grid_entities.production.production_dynamics import (
    SolarProductionDynamics,
)
from energy_net.grid_entities.production.production_unit import ProductionUnit

# Illustrative values from the storage PR example, not measured hardware.
REALISTIC_HOME_BATTERY = {
    "charge_efficiency": 0.95,
    "discharge_efficiency": 0.95,
    "cycle_life": 4000,
    "replacement_cost": 20000,
    "taper_start_soc": 0.8,
    "inverter_idle_loss": 0.008,
    "inverter_load_loss": 0.02,
}


def realistic_home_kwargs(seed=0):
    """PCSEnv kwargs for a noisy home with a lossy battery and rooftop solar."""
    solar = ProductionUnit(
        SolarProductionDynamics({"seed": int(seed)}),
        {"production_capacity": 8.0},
    )
    return {
        "verbosity": 0,
        "include_shortage_penalty": False,
        "consumption_capacity": 6.0,
        "noise_std": 0.2,  # illustrative; about 5% of typical half-hour demand
        "noise_seed": seed,
        "battery_parameters": dict(REALISTIC_HOME_BATTERY),
        "inverter_power_max": 20.0,
        "production_units": [solar],
        "export_surplus": True,
    }
