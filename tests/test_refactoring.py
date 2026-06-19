"""Regression checks for processed hydricity fixtures."""

import gzip
import pickle
from pathlib import Path

import pytest


BASE_ENERGIES = {
    "Freq": 626.3357175918645,
    "CPCMX": 578.1021231394134,
    "wB97MV": 508.7819445146015,
}


@pytest.fixture(scope="module")
def processed_data():
    data_file = Path(__file__).resolve().parent / "fixtures" / "processed_data.pkl.gz"
    if not data_file.exists():
        pytest.skip("processed_data fixture is not available")

    with gzip.open(data_file, "rb") as handle:
        return pickle.load(handle)


def iter_methods(data):
    for dataset_mols in data.values():
        for mol_compound in dataset_mols.values():
            for compound_name, compound_data in mol_compound.items():
                yield compound_name, compound_data


def test_processed_data_structure(processed_data):
    required_fields = {"hydride", "cation", "DeltaE", "DeltaG", "hydricity"}

    for compound_name, compound_data in iter_methods(processed_data):
        assert "Freq" in compound_data, f"Missing Freq data for {compound_name}"
        assert required_fields <= set(compound_data["Freq"])


def test_cpcmx_gibbs_correction(processed_data):
    for _, compound_data in iter_methods(processed_data):
        if "CPCMX" not in compound_data or "Freq" not in compound_data:
            continue

        freq = compound_data["Freq"]
        cpcmx = compound_data["CPCMX"]
        expected = (
            freq["hydride"]["gibbs"]
            - freq["hydride"]["energy"]
            + cpcmx["hydride"]["energy"]
        )

        assert cpcmx["hydride"]["gibbs"] == pytest.approx(expected)


def test_delta_calculations(processed_data):
    for _, compound_data in iter_methods(processed_data):
        for method in ["Freq", "CPCMX", "wB97MV"]:
            if method not in compound_data:
                continue

            method_data = compound_data[method]
            assert method_data["DeltaE"] == pytest.approx(
                method_data["cation"]["energy"] - method_data["hydride"]["energy"]
            )
            assert method_data["DeltaG"] == pytest.approx(
                method_data["cation"]["gibbs"] - method_data["hydride"]["gibbs"]
            )


def test_hydricity_calculation(processed_data):
    for _, compound_data in iter_methods(processed_data):
        for method, base_energy in BASE_ENERGIES.items():
            if method not in compound_data:
                continue

            method_data = compound_data[method]
            assert method_data["hydricity"] == pytest.approx(
                method_data["DeltaG"] - base_energy + 118
            )
