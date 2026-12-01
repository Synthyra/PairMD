"""Zero-leakage unified splitting tests covering monomer-to-complex transitivity and interface closure."""

from __future__ import annotations

import pytest

from pairmd.data.splits import ChainRecord, SystemRecord, assert_zero_leakage, assign_unified_splits


def test_monomer_to_complex_transitivity_and_anchor_locking() -> None:
    # Chain A appears as an ATLAS monomer AND as subunit A of a PINDER-test anchored complex (A, B).
    # Chain B_hom shares a CATH superfamily with B and appears in DynaRepo (B_hom, C).
    # All three systems MUST land together in test so zero sequence/CATH/partner leakage occurs.
    seq_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    seq_b = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    seq_b_hom = "GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG"
    seq_c = "YYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYYY"
    seq_d = "WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"
    seq_e = "KKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK"
    seq_f = "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD"

    systems = [
        SystemRecord("atlas_a", "atlas", "CC BY 4.0", False, ChainRecord.build("atlas_a:A", seq_a, "atlas")),
        SystemRecord(
            "pinder_ab", "pinder", "CC BY 4.0", True,
            ChainRecord.build("pinder_ab:A", seq_a, "pinder"),
            ChainRecord.build("pinder_ab:B", seq_b, "pinder", cath_superfamily="3.40.50.300"),
            interface_cluster="if_1",
            anchor_split="test",
        ),
        SystemRecord(
            "dynarepo_bc", "dynarepo", "Apache-2.0", True,
            ChainRecord.build("dynarepo_bc:A", seq_b_hom, "dynarepo", cath_superfamily="3.40.50.300"),
            ChainRecord.build("dynarepo_bc:B", seq_c, "dynarepo"),
        ),
        SystemRecord("atlas_d", "atlas", "CC BY 4.0", False, ChainRecord.build("atlas_d:A", seq_d, "atlas")),
        SystemRecord("atlas_e", "atlas", "CC BY 4.0", False, ChainRecord.build("atlas_e:A", seq_e, "atlas")),
        SystemRecord("atlas_f", "atlas", "CC BY 4.0", False, ChainRecord.build("atlas_f:A", seq_f, "atlas")),
    ]

    splits, comps = assign_unified_splits(systems, seed=42, use_mmseqs=False)
    assert splits["pinder_ab"] == "test"
    assert splits["atlas_a"] == "test"
    assert splits["dynarepo_bc"] == "test"
    assert comps["pinder_ab"] == comps["atlas_a"] == comps["dynarepo_bc"]


def test_assert_zero_leakage_catches_injected_split_violation() -> None:
    seq_a = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    seq_b = "MNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    ch_a = ChainRecord.build("m1:A", seq_a, "atlas")
    ch_b = ChainRecord.build("c1:B", seq_b, "dynarepo")
    systems = [
        SystemRecord("m1", "atlas", "CC BY 4.0", False, ch_a),
        SystemRecord("c1", "dynarepo", "Apache-2.0", True, ch_a, ch_b),
    ]
    bad_splits = {"m1": "train", "c1": "test"}
    with pytest.raises(AssertionError, match="Sequence leakage"):
        assert_zero_leakage(systems, bad_splits, {ch_a.seq_hash: ch_a.seq_hash, ch_b.seq_hash: ch_b.seq_hash})
