def forecast(data, h):
    # random walk: next value = last observed headline YoY inflation
    return float(data["cpi_yoy"].iloc[-1])
