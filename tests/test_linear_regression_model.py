from hydricity.data import build_pair_df
from hydricity.models import LinearHydricityRegressor


def test_linear_regression_uses_shared_pair_table():
    data = {
        "demo": {
            "mol1": {"CPCMX": _method(1, 3, 20), "wB97MV": _method(2, 5, 30)},
            "mol2": {"CPCMX": _method(2, 5, 25), "wB97MV": _method(4, 8, 40)},
            "mol3": {"CPCMX": _method(3, 7, 30), "wB97MV": _method(6, 11, 50)},
        }
    }
    df = build_pair_df(data, target_method="wB97MV", feature_methods=["CPCMX"])

    assert {"hydricity", "cpcmx_delta_e", "cpcmx_energy_h"} <= set(df.columns)

    model = LinearHydricityRegressor(feature_columns=["cpcmx_delta_e"], test_size=1 / 3)
    metrics = model.fit(df)
    assert metrics["n"] == 1
    assert model.coefficients().iloc[0]["feature"] == "cpcmx_delta_e"


def _method(energy_h, energy_c, hydricity):
    return {
        "hydride": {"energy": energy_h, "dipole": energy_h + 0.1},
        "cation": {"energy": energy_c, "dipole": energy_c + 0.1},
        "DeltaE": energy_c - energy_h,
        "DeltaDipole": energy_c - energy_h,
        "hydricity": hydricity,
    }
