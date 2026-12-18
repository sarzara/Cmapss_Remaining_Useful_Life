"""End-to-end check: train, save, reload and predict, with small test data built from training
engines (load_test is replaced, so the test uses no official test file)."""
import numpy as np

from src import config, data, models, run


def test_final_path_reloads_saved_models(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(models, "GB_GRID", {"max_leaf_nodes": [7], "min_samples_leaf": [100]})
    monkeypatch.setattr(models, "GB_ITERS", [10])
    orig = models.fit_dcnn
    monkeypatch.setattr(models, "fit_dcnn", lambda X, y, seed, Xs, ys, log=None, ckpt=None: orig(X, y, seed, Xs, ys, epochs=2, log=log, ckpt=ckpt))

    dev_preds, _ = run.run_one("FD001", 0)
    pool = run.run_pool("FD001", 0)             # saved models predict the calibration pool
    assert len(pool) == 3 * 40 * config.POOL_CUTS_PER_ENGINE and pool["pred"].notna().all()
    assert set(pool["engine"]) == set(dev_preds.loc[dev_preds["set"].isin(["cal", "val"]), "engine"])

    def fake_test(subset):
        df = data.load_train(subset)
        cut = data.truncate_like_test(df, df["unit"].unique()[:10], 0, 1, config.WINDOWS[subset])
        cut["unit"] = cut["sample"].str.split("_").str[0].astype(int)
        rul = cut.groupby("unit")["rul"].min().to_numpy()
        cut["unit"] = cut["unit"].rank(method="dense").astype(int)
        return cut.drop(columns=["rul", "sample"]), rul

    monkeypatch.setattr(data, "load_test", fake_test)
    final_preds, _ = run.run_one("FD001", 0, final=True)

    for set_name in ["cal", "val"]:   # reloaded models must reproduce development predictions
        a = dev_preds[dev_preds["set"] == set_name].sort_values(["model", "sample"])["pred"].to_numpy()
        b = final_preds[final_preds["set"] == set_name].sort_values(["model", "sample"])["pred"].to_numpy()
        assert np.allclose(a, b, atol=1e-4)
    test = final_preds[final_preds["set"] == "test"]
    assert len(test) == 3 * 10 and test["pred"].notna().all()


def test_interrupted_dcnn_resumes_to_the_same_model(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(96, 15, 14)).astype(np.float32)
    y = rng.uniform(0, 125, size=96).astype(np.float32)
    full = models.fit_dcnn(X, y, 0, X[:16], y[:16], epochs=25, batch=32)

    class Crash(list):            # simulates a restart after epoch 15
        def append(self, v):
            if len(self) == 15:
                raise KeyboardInterrupt
            super().append(v)

    ckpt = tmp_path / "train.pt"
    try:
        models.fit_dcnn(X, y, 0, X[:16], y[:16], epochs=25, batch=32, log=Crash(), ckpt=ckpt)
    except KeyboardInterrupt:
        pass
    assert ckpt.exists()          # last checkpoint at epoch 10
    resumed = models.fit_dcnn(X, y, 0, X[:16], y[:16], epochs=25, batch=32, log=[], ckpt=ckpt)
    assert np.allclose(models.predict(full, X)[0], models.predict(resumed, X)[0], atol=1e-5)
    assert full["params"] == resumed["params"]
