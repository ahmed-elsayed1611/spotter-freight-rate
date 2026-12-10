"""All constants in one place."""
DISTANCE_BANDS = [0, 100, 250, 500, 1000, 1500, 2000, 5000]
OUTLIER_LOW, OUTLIER_HIGH = 0.5, 2.0      # price / normal price of its group (see report section 3)
MIN_LANE_LOADS = 8                        # below this, compare with distance band + equipment + month
LEVEL_SMOOTHING = 20                      # shrinkage for lane / city price levels
LGB_PARAMS = dict(num_leaves=63, min_child_samples=20, learning_rate=0.02, colsample_bytree=0.8,
                  subsample=0.8, subsample_freq=1, reg_lambda=5, objective="huber", n_estimators=346)
SEEDS = (0, 1, 2, 3, 4)
BLEND_WEIGHT_LGB = 0.5
