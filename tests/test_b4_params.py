"""B4: pipeline settings must never reach LightGBM (they would override the search's patience)."""

from flowtok.models import b4_lightgbm


def test_pipeline_settings_are_not_lightgbm_parameters():
    cfg = {"early_stopping": 2, "max_trees": 10, "train_size": None, "learning_rate": 0.1}
    params = b4_lightgbm.lgb_params(cfg)
    assert "early_stopping" not in params and "max_trees" not in params
    assert "train_size" not in params
    assert params["learning_rate"] == 0.1
