"""PHI scrubber (appealio/privacy.py): identifiers out, clinical facts in."""
from appealio import privacy

LETTER = ("Dear Maria J. Gonzalez,\nMember ID: W123456789  DOB: 03/14/1971\n"
          "Phone (415) 555-0134, email maria.gonzalez@example.com, 1234 Market Street, San Francisco, CA 94103.\n"
          "We denied Dupixent (dupilumab) for atopic dermatitis. The patient is a 54-year-old female who failed "
          "topical steroids. Ms. Gonzalez may appeal. Sincerely, Dr. Alan Smith, MD")


def test_identifiers_removed():
    out, counts = privacy.scrub(LETTER)
    for leaked in ("Gonzalez", "Maria", "W123456789", "03/14/1971", "555-0134", "maria.gonzalez@example.com",
                   "1234 Market Street", "Alan Smith"):
        assert leaked not in out, leaked
    assert counts.get("EMAIL") == 1 and counts.get("PHONE") == 1 and counts.get("NAME", 0) >= 2


def test_clinical_facts_kept():
    out, _ = privacy.scrub(LETTER)
    for kept in ("Dupixent (dupilumab)", "atopic dermatitis", "54-year-old female", "topical steroids"):
        assert kept in out, kept


def test_brand_drug_not_a_name():
    out, _ = privacy.scrub("Patient: Diagnosis: obesity. Requested Wegovy (semaglutide) 2.4 mg weekly.")
    assert "Wegovy (semaglutide)" in out
    assert "Patient: Diagnosis:" in out  # a following label is not captured as a name (v3 fix)


def test_name_propagation():
    out, _ = privacy.scrub("Patient: John Q. Public\nLater in the letter, Public reported pain.")
    assert "Public" not in out and "John" not in out


def test_masked_ssn_and_iso_date():
    out, counts = privacy.scrub("SSN XXX-XX-1234, reviewed 2025-07-01.")
    assert "1234" not in out and "2025-07-01" not in out
    assert counts["SSN"] == 1 and counts["DATE"] == 1
