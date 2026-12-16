# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

import numpy as np
import pytest
import stim
from beliefmatching import detector_error_model_to_check_matrices

from relay_bp.stim import CheckMatrices
from relay_bp.stim.sinter.check_matrices import combine_independent_priors
from testdata import filter_detectors_by_basis, get_test_circuit


def _by_support(matrices):
    def rows(matrix, i):
        return tuple(matrix.indices[matrix.indptr[i] : matrix.indptr[i + 1]])

    return {
        rows(matrices.check_matrix, i): (rows(matrices.observables_matrix, i), p)
        for i, p in enumerate(matrices.error_priors)
    }


@pytest.mark.parametrize("mode", [None, True, False])
def test_colliding_labels_use_higher_prior_in_either_order(mode):
    """Both instruction orders select the higher-prior label with the released column and prior."""
    terms = ["error(0.3) D0", "error(0.1) D0 L0"]
    for order in (terms, terms[::-1]):
        dem = stim.DetectorErrorModel("\n".join(order))
        matrices = CheckMatrices.from_dem(dem, decomposed_hyperedges=mode)
        np.testing.assert_array_equal(matrices.check_matrix.toarray(), [[1]])
        np.testing.assert_array_equal(matrices.observables_matrix.toarray(), [[0]])
        np.testing.assert_allclose(matrices.error_priors, [0.34])


def test_undecomposed_hyperedge_uses_higher_prior():
    """An undecomposed hyperedge retains the higher-prior observable set."""
    terms = ["error(0.125) D0 D1 D2 L0 L2", "error(0.0625) D0 D1 D2"]
    for order in (terms, terms[::-1]):
        m = CheckMatrices.from_dem(stim.DetectorErrorModel("\n".join(order)))
        assert _by_support(m)[(0, 1, 2)][0] == (0, 2)


@pytest.mark.parametrize(
    "terms, expected",
    [
        (["error(0.125) D0 L0", "error(0.125) D0"], ()),
        (["error(0.125) D0 L1", "error(0.125) D0 L0 L2"], (0, 2)),
        (["error(0.1) D0", "error(0.1) D0", "error(0.11) D0 L0"], ()),
        (["error(0.125) D0 L1", "error(0.12500000000000003) D0 L2"], (2,)),
    ],
)
def test_ties_and_repeated_labels(terms, expected):
    """Repeated labels combine by odd parity and exact ties use lexicographic order."""
    for order in (terms, terms[::-1]):
        m = CheckMatrices.from_dem(stim.DetectorErrorModel("\n".join(order)))
        assert _by_support(m)[(0,)][0] == expected


def test_labels_inside_decomposed_faults():
    """Conflicting component labels are resolved while edge priors retain their values."""
    terms = ["error(0.3) D0 ^ D1", "error(0.1) D0 L0 ^ D2"]
    for order in (terms, terms[::-1]):
        result = CheckMatrices.from_dem(stim.DetectorErrorModel("\n".join(order)))
        cols = _by_support(result)
        assert cols[(0,)][0] == ()
        assert cols[(0,)][1] == pytest.approx(0.34)
        assert cols[(1,)][1] == pytest.approx(0.3)
        assert cols[(2,)][1] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "decompose, expected",
    [
        (True, {(6, 7): (), (6, 8): (0,)}),
        (False, {(6,): (), (6, 7): ()}),
    ],
)
def test_filtered_color_memory_collisions(decompose, expected):
    """The stored color-memory circuit selects the expected labels on conflicting supports."""
    circuit = get_test_circuit(
        circuit="superdense_color_code_memory_Z", distance=3, rounds=3, error_rate=0.001
    )
    dem = filter_detectors_by_basis(circuit, "Z").detector_error_model(
        decompose_errors=decompose
    )
    columns = _by_support(CheckMatrices.from_dem(dem, prune_decided_errors=False))
    assert {support: columns[support][0] for support in expected} == expected


def _same_sparse(actual, expected):
    assert actual.shape == expected.shape and actual.format == expected.format
    for attr in ("indices", "indptr", "data"):
        np.testing.assert_array_equal(getattr(actual, attr), getattr(expected, attr))


@pytest.mark.parametrize("mode", [None, True, False])
def test_single_collision_preserves_edge_priors_and_column_layout(mode):
    """Resolving one conflict preserves the released detector columns and their priors."""
    dem = stim.DetectorErrorModel("""
        error(0.23) D0 D1 ^ D2 D3
        error(0.12) D0 D2 ^ D1 D3
        error(0.08) D4 L0
        error(0.02) D4
        """)
    released = detector_error_model_to_check_matrices(dem)
    result = CheckMatrices.from_dem(
        dem, decomposed_hyperedges=mode, prune_decided_errors=False
    )
    expected = combine_independent_priors(
        released.hyperedge_to_edge_matrix, released.priors
    )
    _same_sparse(result.check_matrix, released.edge_check_matrix)
    np.testing.assert_array_equal(result.error_priors, expected)
    assert _by_support(result)[(4,)][0] == (0,)


@pytest.mark.parametrize("decompose", [False, True])
def test_collision_free_surface_code_matches_released_matrices(decompose):
    """A collision-free surface memory retains the released sparse matrices and priors."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.001,
    )
    dem = circuit.detector_error_model(decompose_errors=decompose)
    released = detector_error_model_to_check_matrices(
        dem, allow_undecomposed_hyperedges=True
    )
    if decompose:
        h, obs = released.edge_check_matrix, released.edge_observables_matrix
        priors = combine_independent_priors(
            released.hyperedge_to_edge_matrix, released.priors
        )
    else:
        h, obs, priors = (
            released.check_matrix,
            released.observables_matrix,
            released.priors,
        )
    result = CheckMatrices.from_dem(dem, prune_decided_errors=False)
    _same_sparse(result.check_matrix, h)
    _same_sparse(result.observables_matrix, obs)
    np.testing.assert_array_equal(result.error_priors, priors)


@pytest.mark.parametrize(
    "terms, support, expected",
    [
        (["error[a)b ^ L2](0.3) D1 D0 L0", "error(0.1) D0 D1"], (0, 1), (0,)),
        (["error(0.3) L0", "error(0.1)"], (), (0,)),
    ],
)
def test_reordered_and_empty_supports_retain_the_higher_prior_label(
    terms, support, expected
):
    """Tag text, detector order, and empty supports preserve the winning logical label."""
    for order in (terms, terms[::-1]):
        dem = stim.DetectorErrorModel("\n".join(order))
        result = CheckMatrices.from_dem(dem, prune_decided_errors=False)
        assert _by_support(result)[support][0] == expected
