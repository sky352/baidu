"""Immutable feature-selection policy for the feature_examples experiment."""

FROZEN_POLICY = {
    "selector_version": "v1",
    "general_coverage_threshold": 0.01,
    "search_coverage_threshold": 0.005,
    "minimum_support_count": 100,
    "minimum_support_ratio": 0.002,
    "near_constant_ratio": 0.999,
    "non_finite_ratio_threshold": 0.5,
    "drop_duplicates": True,
    "drop_id_like": True,
    "exception_families": {
        "search_presence": {
            "exempt_low_coverage": True,
            "exempt_near_constant": False,
        },
        "search_missingness": {
            "exempt_low_coverage": True,
            "exempt_near_constant": False,
        },
        "search_temporal": {
            "exempt_low_coverage": True,
            "exempt_near_constant": False,
        },
        "search_session": {
            "exempt_low_coverage": True,
            "exempt_near_constant": False,
        },
    },
}

FROZEN_POLICY_HASH = (
    "sha256:dbb2d39da32d7e93c9b40e92713722be7e78562aacdb88dcff7e2d819836fdee"
)
FROZEN_SOURCE_HASH = (
    "sha256:5dc88c3367a7fe6a3f0dcbc31ab06e6659dfac7986f3d941b76963ec7216a321"
)
