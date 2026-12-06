"""
Prototype generation test suite for the crystALL project.
"""

import glob
import os
import shutil
import tempfile
import unittest
import warnings
from unittest.mock import MagicMock, patch

import crystall
from crystall.prototypes import (
    _aggregate_pipeline,
    _normalize_other_targets,
    _query_tag,
    _write_query_yaml,
    comp2acomp_q,
    comp2comp_q,
    element_permutations,
    ordered_allowed_substitutions,
    sorted_elements_list,
)
from crystall.utils.fields import (
    _load_known_fields,
    _suggest_field_typos,
    _warn_unrecognized_fields,
)
from pymatgen.core import Composition, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from ruamel.yaml import YAML
from crystall.tests.test_core import (
    LOCAL_TEST_POSCAR_DIR,
    MPDD_COLLECTION_NAME,
    MPDD_HINT_FIELDS,
    build_mongodb_client,
    seed_mpdd_curated_collection,
)


class TestPrototypeTopLevel(unittest.TestCase):
    """Tests for top-level prototype generation functions (local + MPDD)."""

    def setUp(self) -> None:
        """Set up shared state for local and MPDD-related top-level functions."""
        self.target_formula_local = "Ni22Ru8"
        self.prototype_path_local = LOCAL_TEST_POSCAR_DIR
        self.client = None
        self.db = None
        self.collection = None

        if os.path.exists("Ni22Ru8-local-prototypes"):
            shutil.rmtree("Ni22Ru8-local-prototypes")

    def _setup_mpdd_or_skip(self) -> None:
        """Prepare MPDD fixtures, skipping the test cleanly when MongoDB is unavailable."""
        self.client = build_mongodb_client()
        self.db = self.client["MPDD"]
        self.collection = self.db[MPDD_COLLECTION_NAME]
        self.target_formula_mpdd = "Al26Ru8"

        self.hints = list(MPDD_HINT_FIELDS)
        try:
            seed_mpdd_curated_collection(self.collection)
        except Exception as exc:
            self.skipTest(f"MongoDB unavailable for MPDD tests: {exc}")

    def test_run_local(self) -> None:
        """Test that run_local generates the expected output directory and files."""
        try:
            result = crystall.run_local(
                target_formula=self.target_formula_local,
                prototype_path=self.prototype_path_local,
            )
        except PermissionError as exc:
            self.skipTest(
                f"Local process-pool execution unavailable in this environment: {exc}"
            )

        self.assertEqual(result, "Ni22Ru8-local-prototypes")
        self.assertTrue(
            os.path.isdir(result), "Local prototypes directory was not created."
        )

        files = os.listdir(result)
        self.assertGreater(
            len(files), 0, "run_local did not generate any local prototypes."
        )
        self.assertEqual(len(files), 4, "Incorrect number of files generated.")

        for fname in files:
            with self.subTest(file=fname):
                s = Structure.from_file(os.path.join(result, fname))
                self.assertEqual(
                    s.composition.reduced_composition,
                    Composition(self.target_formula_local).reduced_composition,
                    f"Stoichiometry mismatch in {fname}",
                )

        for fname in files:
            with self.subTest(file=fname):
                s = Structure.from_file(os.path.join(result, fname))
                spgA = SpacegroupAnalyzer(s)
                parts = fname.split("-")
                if len(parts) >= 2:
                    expected_system = parts[1]
                    self.assertEqual(
                        spgA.get_crystal_system(),
                        expected_system,
                        f"Crystal system mismatch in {fname}",
                    )

    def test_run_MPDD(self) -> None:
        """Test the run_MPDD top-level function."""
        self._setup_mpdd_or_skip()
        target_formula = "Al26Ru8"
        collections = [MPDD_COLLECTION_NAME]
        filter_prototypes = "material.structID"
        limit = 100
        result = crystall.run_MPDD(
            target_formula, self.db, collections, "native", filter_prototypes, limit
        )
        self.assertTrue(
            os.path.exists(result), "The directory for MPDD prototypes was not created."
        )
        self.assertTrue(
            result.endswith("native)") or result.endswith("prototypes"),
            f"Unexpected directory name: {result}",
        )
        files = os.listdir(result)
        self.assertEqual(
            len(files),
            5,
            "Expected 5 structure files for Al26Ru8 native prototypes (all Al-Ru system).",
        )
        s = Structure.from_file(os.path.join(result, files[0]))
        spgA = SpacegroupAnalyzer(s)
        self.assertIsNotNone(spgA.get_crystal_system())

    def test_run_MPDD_devs(self) -> None:
        """Test the run_MPDD_devs / compositional MPDD top-level function."""
        self._setup_mpdd_or_skip()
        target_composition = "Al26Ru8"
        devs = {"Al": 10, "Ru": 10}
        collections = [MPDD_COLLECTION_NAME]
        filter_prototypes = "material.structID"
        limit = 100
        result = crystall.run_MPDD_devs(
            target_composition,
            devs,
            self.db,
            collections,
            "native",
            filter_prototypes,
            limit,
        )
        self.assertTrue(
            os.path.exists(result),
            "The directory for compositional MPDD prototypes was not created.",
        )
        files = os.listdir(result)
        self.assertEqual(
            len(files),
            5,
            "Expected 5 structure files for Al26Ru8 native prototypes (all Al-Ru system).",
        )
        s = Structure.from_file(os.path.join(result, files[0]))
        spgA = SpacegroupAnalyzer(s)
        self.assertIsNotNone(spgA.get_crystal_system())

    def test_sorted_elements_list(self) -> None:
        """Test sorted_elements_list returns a sorted list of element symbols."""
        comp = Composition("Ni2AlZr3")
        result = sorted_elements_list(comp)
        self.assertEqual(result, [["Al"], ["Ni"], ["Zr"]])

    def test_element_permutations(self) -> None:
        """Test element_permutations generates permutations within stoichiometric groups."""
        sEL_single = [["A", "B", "C"]]
        perms_single = element_permutations(sEL_single)
        self.assertEqual(len(perms_single), 6)
        expected_single = [
            ["A", "B", "C"],
            ["A", "C", "B"],
            ["B", "A", "C"],
            ["B", "C", "A"],
            ["C", "A", "B"],
            ["C", "B", "A"],
        ]
        self.assertEqual(perms_single, expected_single)

        sEL_multi = [["A", "B"], ["C"]]
        perms_multi = element_permutations(sEL_multi)
        self.assertEqual(len(perms_multi), 2)
        self.assertEqual(perms_multi, [["A", "B", "C"], ["B", "A", "C"]])

        sEL_two_pairs = [["A", "B"], ["C", "D"]]
        perms_pairs = element_permutations(sEL_two_pairs)
        self.assertEqual(len(perms_pairs), 4)
        self.assertIn(["A", "B", "C", "D"], perms_pairs)
        self.assertIn(["B", "A", "D", "C"], perms_pairs)

    def test_comp2acomp_q(self) -> None:
        """Test comp2acomp_q builds a valid anonymized composition MPDD query."""
        comp = {"A": 2, "B": 1}
        devs = {"A": 1, "B": 1}
        q = comp2acomp_q(comp, devs)

        self.assertIn("material.nComponents", q)
        self.assertEqual(q["material.nComponents"], 2)
        keys = [k for k in q if k.startswith("material.sortedFractionsDict.c")]
        self.assertGreater(len(keys), 0)

    def test_comp2comp_q(self) -> None:
        """Test comp2comp_q builds a valid composition-dictionary MPDD query."""
        comp = {"Ni": 500, "Ru": 500}
        devs = {"Ni": 100, "Ru": 100}
        q = comp2comp_q(comp, devs)

        self.assertIn("material.system", q)
        for el in comp:
            key = f"material.compositionDictionary.{el}"
            self.assertIn(key, q)
            self.assertIn("$gte", q[key])
            self.assertIn("$lte", q[key])
            self.assertEqual(q[key]["$gte"], 0.4)
            self.assertEqual(q[key]["$lte"], 0.6)

    def test_ordered_allowed_substitutions(self) -> None:
        """Test ordered_allowed_substitutions returns distinct-element permutations."""
        target = {"A": 1, "B": 1}
        devs = {"A": 0, "B": 0}
        prototype = {"X": 1, "Y": 1}

        subs = ordered_allowed_substitutions(target, devs, prototype)
        self.assertIn(("A", "B"), subs)
        self.assertIn(("B", "A"), subs)
        for tpl in subs:
            self.assertEqual(len(tpl), len(set(tpl)))

    def test_query_tag(self) -> None:
        """_query_tag must be empty for None/{} other_targets, deterministic, order-independent,
        and sensitive to formula_str, source_str, and other_targets contents."""
        formula = "Al26Ru8"
        source = "MPDD(curated)"

        self.assertEqual(_query_tag(formula, source, None), "")
        self.assertEqual(_query_tag(formula, source, {}), "")
        self.assertEqual(_query_tag("OtherFormula", "MPDD(other)", None), "")

        t1 = _query_tag(formula, source, {"material.dimensionality": 2})
        self.assertTrue(t1.startswith("-q"))
        self.assertEqual(len(t1), 10)

        self.assertEqual(
            t1, _query_tag(formula, source, {"material.dimensionality": 2})
        )
        self.assertEqual(
            _query_tag(
                formula,
                source,
                {"material.dimensionality": 2, "material.spaceGroup": 191},
            ),
            _query_tag(
                formula,
                source,
                {"material.spaceGroup": 191, "material.dimensionality": 2},
            ),
        )
        self.assertNotEqual(
            t1, _query_tag(formula, source, {"material.dimensionality": 3})
        )
        self.assertNotEqual(
            t1, _query_tag("DifferentFormula", source, {"material.dimensionality": 2})
        )
        self.assertNotEqual(
            t1,
            _query_tag(formula, "MPDD(experimental)", {"material.dimensionality": 2}),
        )

    def test_normalize_other_targets(self) -> None:
        """_normalize_other_targets drops composition-implied entries per query_mode,
        passes everything else through (including typos, operator forms, unrelated keys)."""
        target = "Mn4Al11"

        self.assertEqual(
            _normalize_other_targets(target, None, "exact-composition"), {}
        )
        self.assertEqual(_normalize_other_targets(target, {}, "exact-composition"), {})

        unrelated = {"material.dimensionality": 2, "properties.STAB_SIPFENN_NN30": 0}
        for mode in (
            "exact-composition",
            "composition-range",
            "anonymized-formula",
            "fraction-range",
        ):
            with self.subTest(mode=mode):
                self.assertEqual(
                    _normalize_other_targets(target, unrelated, mode), unrelated
                )

        for mode in (
            "exact-composition",
            "composition-range",
            "anonymized-formula",
            "fraction-range",
        ):
            with self.subTest(mode=mode, key="material.nComponents (matches)"):
                self.assertEqual(
                    _normalize_other_targets(target, {"material.nComponents": 2}, mode),
                    {},
                )

        self.assertEqual(
            _normalize_other_targets(
                target, {"material.nComponents": 3}, "exact-composition"
            ),
            {"material.nComponents": 3},
        )

        exact_all_matching = {
            "material.nComponents": 2,
            "material.elements": ["Al", "Mn"],
            "material.system": "Al-Mn",
            "material.formula": "Mn4Al11",
            "material.reducedFormula": "Mn4Al11",
            "material.anonymizedFormula": "A4B11",
        }
        self.assertEqual(
            _normalize_other_targets(target, exact_all_matching, "exact-composition"),
            {},
        )

        cr_input = {
            "material.nComponents": 2,
            "material.elements": ["Al", "Mn"],
            "material.system": "Al-Mn",
            "material.formula": "Mn4Al11",
            "material.reducedFormula": "Mn4Al11",
            "material.anonymizedFormula": "A4B11",
        }
        self.assertEqual(
            _normalize_other_targets(target, cr_input, "composition-range"),
            {
                "material.formula": "Mn4Al11",
                "material.reducedFormula": "Mn4Al11",
                "material.anonymizedFormula": "A4B11",
            },
        )

        af_input = {
            "material.nComponents": 2,
            "material.anonymizedFormula": "A4B11",
            "material.elements": ["Al", "Mn"],
            "material.system": "Al-Mn",
        }
        self.assertEqual(
            _normalize_other_targets(target, af_input, "anonymized-formula"),
            {"material.elements": ["Al", "Mn"], "material.system": "Al-Mn"},
        )

        fr_input = {
            "material.nComponents": 2,
            "material.anonymizedFormula": "A4B11",
            "material.elements": ["Al", "Mn"],
            "material.system": "Al-Mn",
        }
        self.assertEqual(
            _normalize_other_targets(target, fr_input, "fraction-range"),
            {
                "material.anonymizedFormula": "A4B11",
                "material.elements": ["Al", "Mn"],
                "material.system": "Al-Mn",
            },
        )

        for written in ("Mn4Al11", "Mn4 Al11", "Al11Mn4", "Al11 Mn4"):
            with self.subTest(formula_written_as=written):
                self.assertEqual(
                    _normalize_other_targets(
                        target, {"material.formula": written}, "exact-composition"
                    ),
                    {},
                )

        for written in (["Al", "Mn"], ["Mn", "Al"]):
            with self.subTest(elements_written_as=written):
                self.assertEqual(
                    _normalize_other_targets(
                        target, {"material.elements": written}, "exact-composition"
                    ),
                    {},
                )

        operator_inputs = [
            {"material.nComponents": {"$gte": 2}},
            {"material.nComponents": {"$in": [2, 3]}},
            {"material.anonymizedFormula": {"$ne": "AB"}},
            {"material.elements": {"$exists": True}},
        ]
        for op_in in operator_inputs:
            with self.subTest(operator_form=op_in):
                self.assertEqual(
                    _normalize_other_targets(target, op_in, "exact-composition"),
                    op_in,
                )

        mismatches = {
            "material.nComponents": 5,
            "material.elements": ["Fe", "O"],
            "material.system": "Fe-O",
            "material.anonymizedFormula": "AB2",
            "material.reducedFormula": "FeO2",
            "material.formula": "Fe2O3",
        }
        self.assertEqual(
            _normalize_other_targets(target, mismatches, "exact-composition"),
            mismatches,
        )

        self.assertEqual(
            _normalize_other_targets(
                Composition("Mn4Al11"),
                {"material.nComponents": 2},
                "exact-composition",
            ),
            {},
        )

    def test_write_query_yaml(self) -> None:
        """_write_query_yaml writes a YAML metadata file inside the output directory."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "Al26Ru8-MPDD(curated)-prototypes(native)")
            os.mkdir(out_dir)
            _write_query_yaml(
                out_dir,
                target_formula="Al26Ru8",
                target_prototypes="native",
                limit=10,
                other_targets={"material.dimensionality": 2},
            )

            yaml_path = os.path.join(out_dir, "query.yaml")
            self.assertTrue(os.path.isfile(yaml_path))
            self.assertFalse(os.path.exists(out_dir + "_query.yaml"))

            with open(yaml_path) as f:
                data = YAML(typ="safe", pure=True).load(f)
            self.assertEqual(data["target_formula"], "Al26Ru8")
            self.assertEqual(data["target_prototypes"], "native")
            self.assertEqual(data["limit"], 10)
            self.assertEqual(data["other_targets"], {"material.dimensionality": 2})

    def test_load_known_fields(self) -> None:
        """_load_known_fields returns a frozenset of YAML-listed paths plus
        dynamically-derived material.compositionDictionary.<symbol> leaves."""
        fields = _load_known_fields()
        self.assertIsInstance(fields, frozenset)

        for path in (
            "material.nComponents",
            "material.elements",
            "material.reducedFormula",
            "material.system",
            "metadata.parentDatabase",
            "properties.EF_SIPFENN_NN30",
        ):
            self.assertIn(path, fields)

        for symbol in ("H", "He", "C", "Fe", "Al"):
            self.assertIn(f"material.compositionDictionary.{symbol}", fields)

    def test_suggest_field_typos(self) -> None:
        """_suggest_field_typos warns on close-match field and operator typos,
        silent on exact matches, no-close-match keys, and payload dicts."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({})
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({"material.nComponents": 2})
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({"material.reducedmassAll": 5})
            self.assertEqual(len(w), 1)
            msg = str(w[0].message)
            self.assertIn("material.reducedmassAll", msg)
            self.assertIn("material.reducedMassAll", msg)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({"totally.madeUpField": 1})
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({"material.density": {"$exsits": True}})
            self.assertEqual(len(w), 1)
            msg = str(w[0].message)
            self.assertIn("$exsits", msg)
            self.assertIn("$exists", msg)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos({"material.density": {"$gte": 5}})
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _suggest_field_typos(
                {"material.compositionDictionary": {"Mn": 0.27, "Al": 0.73}}
            )
            self.assertEqual(len(w), 0)

    def test_warn_unrecognized_fields(self) -> None:
        """_warn_unrecognized_fields warns when any key is not in _KNOWN_FIELDS,
        listing only the unrecognized keys; silent when everything is known."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unrecognized_fields({})
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unrecognized_fields(
                {
                    "material.nComponents": 2,
                    "material.dimensionality": 2,
                }
            )
            self.assertEqual(len(w), 0)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unrecognized_fields(
                {
                    "material.nComponents": 2,
                    "totally.madeUpField": 5,
                }
            )
            self.assertEqual(len(w), 1)
            msg = str(w[0].message)
            self.assertIn("totally.madeUpField", msg)
            self.assertNotIn("material.nComponents", msg)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unrecognized_fields({"fake.one": 1, "fake.two": 2})
            self.assertEqual(len(w), 1)
            msg = str(w[0].message)
            self.assertIn("fake.one", msg)
            self.assertIn("fake.two", msg)

    def test_aggregate_pipeline_msgs(self) -> None:
        """_aggregate_pipeline wraps string msgs and accepts tuple/list msgs without character slicing."""
        mock_col = MagicMock()
        mock_col.aggregate.return_value = [{"result": 1}]

        with patch("crystall.prototypes.yaspin") as mock_yaspin:
            _aggregate_pipeline(mock_col, [], msgs="single message")
            mock_yaspin.assert_called_once_with(text="single message")

        with patch("crystall.prototypes.yaspin") as mock_yaspin:
            _aggregate_pipeline(mock_col, [], msgs=("msg1", "msg2"))
            mock_yaspin.assert_called_once_with(text="msg1")

        with patch("crystall.prototypes.yaspin") as mock_yaspin:
            _aggregate_pipeline(mock_col, [])
            mock_yaspin.assert_called_once_with(
                text="rɛplacing elɛments in thɛ prototypes"
            )

    def test_core_reexports_prototype_helpers(self) -> None:
        """crystall.core re-exports prototype helpers introduced in main."""
        from crystall import core

        self.assertIs(core._query_tag, _query_tag)
        self.assertIs(core._normalize_other_targets, _normalize_other_targets)
        self.assertIs(core._write_query_yaml, _write_query_yaml)
        self.assertIs(core._aggregate_pipeline, _aggregate_pipeline)

    def tearDown(self) -> None:
        """Clean up any local and MPDD-generated directories after each test."""
        if self.client is not None:
            self.client.close()

        for pattern in [
            "Ni22Ru8*prototypes*",
            "Ni26Ru8*prototypes*",
            "Al26Ru8*prototypes*",
        ]:
            for path in glob.glob(pattern):
                if os.path.isdir(path):
                    shutil.rmtree(path)
                elif os.path.isfile(path):
                    os.remove(path)


if __name__ == "__main__":
    unittest.main()
