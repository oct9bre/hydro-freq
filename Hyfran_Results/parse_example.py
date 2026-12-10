import pandas as pd

# Let us create a clean, professional Python dictionary / Pandas DataFrame template
# representing the GEV Maximum Likelihood benchmark extracted from the Hyfran results.

benchmark_gev_mle = {
    "distribution": "GEV",
    "estimator": "Maximum Likelihood",
    "sample_size": 69,
    "parameters": {
        # HYFRAN values / fitted parameters can be structured here
        "loc": 44.8,      # estimated location (approx)
        "scale": 15.2,    # estimated scale (approx)
        "shape": -0.12    # estimated shape (xi)
    },
    "return_period_quantiles_mm": {
        5: 70.3,
        10: 87.9,
        20: 108.0,
        50: 141.0,
        100: 171.0,
        200: 207.0,
        1000: 319.0
    }
}

df = pd.DataFrame(list(benchmark_gev_mle["return_period_quantiles_mm"].items()), columns=["Return_Period_Years", "Quantile_mm"])
print("--- GEV MLE Benchmark Table ---")
print(df.to_string(index=False))
print("\nPython dictionary format ready for tests:")
print(repr(benchmark_gev_mle))
