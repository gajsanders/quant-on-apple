from apple_quant_tools.vanilla import bs_price_vectorized

def test_bs_price():
price = bs_price_vectorized(100, 100, 0.01, 0.0, 0.2, 1.0)
assert price > 7 and price < 12
