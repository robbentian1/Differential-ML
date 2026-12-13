import numpy as np

from differential_ml.portfolio import Position, aggregate, hedge_comparison


def test_quantities_multipliers_and_shared_factor_mapping():
    positions = [
        Position("one", "unused", 2, 100, (1,)),
        Position("three", "unused", -3, 1, (0, 1, 2)),
    ]

    def evaluator(position, state):
        if position.name == "one":
            np.testing.assert_array_equal(state, [110, 0.2, 0.03])
            return 5.0, np.array([0.5, 10.0, 20.0])
        return 20.0, np.array([0.1, 0.2, 0.3, 30.0, 40.0])

    value, gradient, rows = aggregate(positions, [100, 110, 120, 0.2, 0.03], evaluator)
    assert value == 940
    np.testing.assert_allclose(gradient, [-0.3, 99.4, -0.9, 1910, 3880])
    assert rows[0]["vega_per_1pct"] == 20
    assert rows[0]["rho_per_1bp"] == 0.4


def test_hedges_obey_size_constraints_and_reduce_targeted_exposure():
    gradient = np.array([10.0, -20.0, 5.0, 100.0, 30.0])
    results = hedge_comparison(gradient, [100, 100, 100, 0.25, 0.03])
    for result in results:
        assert max(abs(np.asarray(result["quantities"]))) <= 250
        assert result["scaled_risk_after"] <= result["scaled_risk_before"] + 1e-10
        assert result["assumed_transaction_cost"] >= 0
    assert results[1]["scaled_risk_after"] < results[0]["scaled_risk_after"]
