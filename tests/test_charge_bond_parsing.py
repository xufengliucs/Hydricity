"""Tests for ORCA charge and bond-order parsing."""

from pathlib import Path

from hydricity.data.parsers import VacuumEnergyParser


SAMPLE_ORCA_OUTPUT = """
FINAL SINGLE POINT ENERGY -152.34567891234

Magnitude (Debye)                  :    2.3456

HOMO :  -0.3456 eV
LUMO :  +0.1234 eV

MULLIKEN ATOMIC CHARGES
---
    0    C      -0.1234
    1    H       0.0456
    2    H       0.0389
    3    H       0.0389
---

LOEWDIN ATOMIC CHARGES
---
    0    C      -0.0987
    1    H       0.0329
    2    H       0.0329
    3    H       0.0329
---

HIRSHFELD ATOMIC CHARGES
---
    0    C      -0.0654
    1    H       0.0218
    2    H       0.0218
    3    H       0.0218
---

MAYER BOND ORDERS
=========================
    B(    0,    1)    0.9876
    B(    0,    2)    0.9876
    B(    0,    3)    0.9876
=========================

WIBERG BOND ORDERS
=========================
    B(    0,    1)    0.9834
    B(    0,    2)    0.9834
    B(    0,    3)    0.9834
=========================
"""


def test_charge_and_bond_parsing(tmp_path: Path):
    output_file = tmp_path / "orca.out"
    output_file.write_text(SAMPLE_ORCA_OUTPUT)

    results, error = VacuumEnergyParser().parse(output_file)

    assert error is None
    assert results["dipole"] == 2.3456
    assert results["mulliken_charges"] == [-0.1234, 0.0456, 0.0389, 0.0389]
    assert results["loewdin_charges"] == [-0.0987, 0.0329, 0.0329, 0.0329]
    assert results["hirshfeld_charges"] == [-0.0654, 0.0218, 0.0218, 0.0218]
    assert results["mayer_bond_orders"] == {
        (0, 1): 0.9876,
        (0, 2): 0.9876,
        (0, 3): 0.9876,
    }
    assert results["wiberg_bond_orders"] == {
        (0, 1): 0.9834,
        (0, 2): 0.9834,
        (0, 3): 0.9834,
    }
