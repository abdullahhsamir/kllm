def test_kaggle_sdk_loads():
    """kaggle_ops imports the Kaggle SDK lazily, so a missing dependency only shows up at login time."""
    from kaggle.api.kaggle_api_extended import AuthMethod, KaggleApi  # noqa: F401
